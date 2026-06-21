"""Pure RRT Fidelity Attention — the softmax-free relational router.

The "true-true" RRT attention head: every classical normalisation
mechanism is removed and each edge is evaluated **independently** by its
own thermodynamic signal-to-noise ratio.  The pipeline is::

    1. Raw relational attempt (Prop 1.1):
           x_ij = (Q_i . K_j) / sqrt(d)            # cosine-scale dot product

    2. EML chronology freeze-out (Prop 1.2 / Axiom A5):
           eta_ij = max( exp(x_ij) - ln(i - j),  0 )

       The ln(i - j) penalty *is* the Arrow of Time.  Edges whose
       semantic exp(x) cannot pay the chronology bill die instantly
       (the ReLU sets them to a mathematical zero -- no soft floor).

    3. L^n fidelity gate (Theorem 5.10 / Postulate 4.10), n = 1.25:
           mu_ij = eta_ij / (1 + eta_ij^n)^(1/n)

       Bounded *per edge* in [0, 1) with no global denominator.  This
       is the line that replaces softmax: every edge is gated by its
       own SNR against the thermal bath, not by a competition with its
       siblings.  A token can hold 50 strong connections at once if
       the substrate can pay for them.

    4. Information transfer:
           Y_i = sum_j  mu_ij * V_j

       NO row-sum normalisation, NO softmax, NO fallback uniform
       attention.  If every j is severed, Y_i is exactly zero and the
       residual stream carries x_i through unchanged.

Why this drops compute (in principle):
    * The ReLU in step 2 drives genuinely-distant edges to *exact* zero,
      so the eta matrix is sparse by construction.  A fused kernel can
      skip those zeros entirely.  This PyTorch reference still
      materialises a dense (T, T) intermediate -- it is a *behavioural*
      prototype, like the rest of this repo.
    * No O(T) reduction across the row (softmax denominator) is needed.
    * The downstream LayerNorm in the next block handles the
      sum-magnitude normalisation that softmax used to do -- it plays
      the role of the Load bath L_u from Definition 3.1.

Implementation notes:
    * Like ``engine='eml'``, the learned positional embedding ``wpe``
      is *removed* upstream in ``model.py``: chronology is generated
      *here*, so the position table would be redundant.
    * The exponent ``n`` reads from ``config.rrt_mlp_n`` (defaults to
      1.25).  We reuse that knob because Postulate 4.10 says the
      critical backbone exponent is the same constant everywhere it
      appears -- there is one universe, one n.
    * The ``exp()`` and the fractional ``pow()`` are promoted to fp32
      under autocast for the same reason the EML branch does it: those
      are the only places the operator can blow up.  Output is cast
      back to the input dtype before the matmul with V.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

import rrt_attention  # only for the Ledger type-hint and consistency with the dense path

# Optional Triton kernel.  We import lazily here so the PyTorch reference
# path keeps working on CPU-only / Triton-less environments; the dispatch
# decision happens per-forward in _should_use_triton_kernel().
try:
    from rrt_pure_kernel import (
        pure_rrt_attention as _triton_pure_rrt_attention,
        pure_rrt_attention_sparse as _triton_pure_rrt_attention_sparse,
    )
    _TRITON_KERNEL_AVAILABLE = True
    _TRITON_IMPORT_ERROR: Optional[BaseException] = None
except Exception as _exc:  # pragma: no cover -- exercised on import-time fallback
    _triton_pure_rrt_attention = None
    _triton_pure_rrt_attention_sparse = None
    _TRITON_KERNEL_AVAILABLE = False
    _TRITON_IMPORT_ERROR = _exc


class PureRRTAttention(nn.Module):
    """Softmax-free causal attention head.

    Drop-in replacement for ``CausalSelfAttention`` (same I/O signature
    ``(B, T, C) -> (B, T, C)``) so ``Block`` can swap it in by branching
    on ``config.engine == 'pure_rrt'``.

    No row-sum, no softmax, no uniform-attention fallback.  Each edge
    survives or dies on its own SNR.
    """

    def __init__(
        self,
        config,
        block_id: int = 0,
        ledger: Optional["rrt_attention.LandauerLedger"] = None,
    ):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        # Same QKV / output / dropout machinery as CausalSelfAttention so
        # the parameter count and optimiser groups are identical between
        # the dense, EML and pure_rrt engines -- a fair-fight ablation.
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

        # Hooks kept for ledger compatibility; pure_rrt does not currently
        # log severance events (every edge already has an honest, hard
        # zero before mu, so there is nothing extra to "sever").
        self.block_id = block_id
        self.ledger = ledger

        # Numerical safety on exp(): same clamp the EML branch uses.
        self.eml_x_clamp = getattr(config, 'eml_x_clamp', 20.0)

        # Kernel dispatch mode:
        #   'auto'    : use Triton on CUDA if available; else PyTorch.
        #   'triton'  : require Triton; assert at runtime if missing/CPU.
        #   'pytorch' : force the PyTorch reference path (for fair-fight
        #               benchmarks and sparsity telemetry, which only the
        #               PyTorch path materialises -- see caveat below).
        self.kernel_mode: str = str(getattr(config, 'pure_rrt_kernel', 'auto'))
        if self.kernel_mode not in ('auto', 'triton', 'pytorch'):
            raise ValueError(
                f"pure_rrt_kernel must be one of 'auto'|'triton'|'pytorch'; "
                f"got {self.kernel_mode!r}"
            )

        # Triton tile sizes.  64x64 is a sane default on Ampere SM86 with
        # head_dim <= 128.  Override via config if you autotune.
        self.kernel_block_m: int = int(getattr(config, 'pure_rrt_block_m', 64))
        self.kernel_block_n: int = int(getattr(config, 'pure_rrt_block_n', 64))

        # Block-sparse admissibility kernel (see rrt_pure_kernel.py
        # PureRRTKernelSparseFn).  When True, a pre-pass kernel emits a
        # per-tile-pair bitmap and the sparse fwd/bwd kernels skip
        # provably-dead tiles outright.  No numerical change vs the
        # dense kernel (skipped tiles contribute exactly zero by
        # construction) but real FLOP savings once the model trains in
        # enough sparsity to make the bitmap pre-pass earn its keep.
        #   sparse_bound : 'l2' (Cauchy-Schwarz; tight)
        #                  'linf' (looser, fewer skips; sometimes faster
        #                          on small T because the comparison is
        #                          element-wise and the bound is trivial)
        self.use_sparse: bool = bool(getattr(config, 'pure_rrt_sparse', False))
        self.sparse_bound: str = str(getattr(config, 'pure_rrt_sparse_bound', 'l2'))
        if self.sparse_bound not in ('l2', 'linf'):
            raise ValueError(
                f"pure_rrt_sparse_bound must be one of 'l2'|'linf'; "
                f"got {self.sparse_bound!r}"
            )

        # n = 1.25 (Postulate 4.10).  Stored as a non-persistent buffer
        # so state_dict round-trips behave but the value never receives
        # a gradient (it is a physical constant, not a hyperparameter).
        n = float(getattr(config, 'rrt_mlp_n', 1.25))
        self.register_buffer("n", torch.tensor(n), persistent=False)

        # Pre-compute the EML chronology penalty ln(i - j), clamped so
        # the diagonal (a token attending to itself) takes ln(1) = 0 and
        # pays *no* chronology penalty.  Strict-upper triangle is also
        # set to 1; that region is killed by the causal mask below, this
        # just keeps log() finite everywhere.
        T = config.block_size
        i_idx = torch.arange(T).view(T, 1)
        j_idx = torch.arange(T).view(1, T)
        y_dist = torch.clamp(i_idx - j_idx, min=1).to(torch.float32)
        self.register_buffer(
            "eml_log_dist",
            torch.log(y_dist).view(1, 1, T, T),
            persistent=False,
        )

        # Causal mask, identical shape to CausalSelfAttention's so the
        # ``crop_block_size`` model-surgery method in GPT can resize it.
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(T, T)).view(1, 1, T, T),
        )

        # Native EML freeze-out telemetry.
        # Counts how many causally-valid (i.e., j <= i) attention edges
        # are driven to *exact* zero by ReLU(exp(x) - ln y) over a window
        # of forward passes.  This is the "natural" sparsity of pure_rrt
        # -- no Postulate 3.8 C_max severance is involved here.
        # Stored as Python ints (not buffers) so they never participate
        # in autograd / state_dict / device transfer.
        self._sparsity_zeros = 0
        self._sparsity_total = 0

    def _should_use_triton_kernel(self, q: torch.Tensor) -> bool:
        """Decide between the Triton kernel and the PyTorch reference.

        * 'pytorch'  -> never use Triton.
        * 'triton'   -> require Triton; raise loudly if unavailable / CPU.
        * 'auto'     -> Triton iff inputs are on CUDA and the kernel
                        module imported successfully.
        """
        if self.kernel_mode == 'pytorch':
            return False
        if self.kernel_mode == 'triton':
            if not _TRITON_KERNEL_AVAILABLE:
                raise RuntimeError(
                    "pure_rrt_kernel='triton' was requested but the Triton "
                    "kernel module failed to import. Original error: "
                    f"{_TRITON_IMPORT_ERROR!r}"
                )
            if not q.is_cuda:
                raise RuntimeError(
                    "pure_rrt_kernel='triton' requires CUDA inputs; got "
                    f"device={q.device}."
                )
            return True
        # 'auto'
        return q.is_cuda and _TRITON_KERNEL_AVAILABLE

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()

        # ---- QKV split (same as CausalSelfAttention) --------------------
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        hs = C // self.n_head
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)  # (B, nh, T, hs)
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)

        if self._should_use_triton_kernel(q):
            y_core = self._forward_triton(q, k, v)
        else:
            y_core = self._forward_pytorch(q, k, v, B=B, T=T)

        # ---- Output projection (shared by both paths) -------------------
        y = y_core.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y

    # -----------------------------------------------------------------
    # PyTorch reference path -- materialises the full (T, T) attention
    # matrix.  Used for: CPU forward, fair-fight benchmarks, AND for
    # collecting the native EML freeze-out telemetry (which the Triton
    # kernel cannot expose without materialising the matrix it was
    # specifically written to avoid materialising; see caveat below).
    # -----------------------------------------------------------------
    def _forward_pytorch(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        B: int,
        T: int,
    ) -> torch.Tensor:
        # ---- Step 1: raw relational attempt -----------------------------
        # x_ij = (Q_i . K_j) / sqrt(d).  The sqrt(d) scaling is kept for
        # apples-to-apples comparability with the dense and EML engines;
        # without it exp(x) would blow up at modest n_embd.
        hs = q.size(-1)
        signal = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(hs))

        # Promote to fp32 around the exp() -- the only place the EML
        # operator can saturate under autocast.  The clamp keeps
        # exp(signal) <= ~5e8, well inside fp32.
        signal_f = signal.float()
        if self.eml_x_clamp is not None:
            signal_f = signal_f.clamp(max=self.eml_x_clamp)

        # ---- Step 2: EML chronology freeze-out --------------------------
        log_y = self.eml_log_dist[:, :, :T, :T]
        eta = torch.relu(torch.exp(signal_f) - log_y)        # (B, nh, T, T)

        # Strict upper triangle (j > i) belongs to the future; force it
        # to *exact* zero so mu(eta=0) = 0 and the future contributes
        # nothing.  We use 0.0 directly (not -inf as softmax would) --
        # the L^n gate fires AFTER this, and mu(0) = 0 / 1 = 0 exactly.
        causal = self.bias[:, :, :T, :T]
        eta = eta.masked_fill(causal == 0, 0.0)

        # Native freeze-out telemetry.  Count zeros in eta and subtract
        # the cells we just zeroed by masking the future.
        with torch.no_grad():
            n_zero_in_eta = int((eta == 0).sum().item())
            n_future_cells = B * self.n_head * (T * (T - 1) // 2)
            n_causal_cells = B * self.n_head * (T * (T + 1) // 2)
            self._sparsity_zeros += n_zero_in_eta - n_future_cells
            self._sparsity_total += n_causal_cells

        # ---- Step 3: L^n fidelity gate ----------------------------------
        # mu = eta / (1 + eta^n)^(1/n).  Bounded in [0, 1) per edge,
        # NO global denominator across j.  This is the softmax killer.
        n = float(self.n)
        mu = eta / (1.0 + eta.pow(n)).pow(1.0 / n)            # fp32

        # Cast back to the original (possibly autocast) dtype for the
        # matmul with V, then apply attention dropout per edge (physically
        # correct semantic: dropout severs random EML channels).
        mu = mu.to(signal.dtype)
        mu = self.attn_dropout(mu)

        # ---- Step 4: information transfer -------------------------------
        # NO row normalisation. If a row of mu is all zero, that token's
        # attention output is exactly zero and the residual stream in
        # ``Block`` (x = x + attn(ln(x))) carries x through unchanged.
        return mu @ v                                         # (B, nh, T, hs)

    # -----------------------------------------------------------------
    # Triton kernel path -- fused EML + L^n + V matmul; eta and mu are
    # never materialised in HBM, log_y is computed on-the-fly from tile
    # indices.  Memory cost drops from O(T^2) to O(T) for the attention
    # itself; only Q/K/V/O remain in HBM.
    #
    # *** TECH DEBT (high priority): per-edge dropout ***
    # The PyTorch path applies ``attn_dropout`` to mu -- that is, it
    # severs random EML edges, which is the *physically correct*
    # semantic (Postulate 3.8-style channel severance).  The Triton
    # kernel does NOT materialise mu, so per-edge dropout cannot be
    # applied without either: (a) materialising mu in HBM (defeating
    # the whole point), or (b) generating a per-edge Bernoulli mask
    # inside the kernel and threading it through forward + backward
    # (significant additional kernel surface).
    #
    # MVP compromise: we apply ``attn_dropout`` to the kernel's *output*
    # tensor y (B, nh, T, hs).  This drops random output channels per
    # token, which is structurally different from per-edge severance --
    # it is closer in spirit to a "thermodynamic noise floor on the
    # information delivered to each receiver", but it is NOT the same
    # operator the PyTorch reference applies.  Treat this difference as
    # a deliberate Phase-3-MVP gap, not a feature.
    #
    # *** TELEMETRY CAVEAT ***
    # The Triton path cannot update _sparsity_zeros / _sparsity_total
    # without materialising eta (defeating the whole point of using the
    # kernel).  When running with kernel_mode != 'pytorch', the native
    # freeze-out telemetry is silently zero; downstream readers
    # (collect_eml_sparsity in model.py, benchmarks.py plots) should
    # interpret total==0 as "telemetry unavailable for this run" and
    # either fall back to a sampled PyTorch forward or skip the plot.
    # -----------------------------------------------------------------
    def _forward_triton(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        assert _triton_pure_rrt_attention is not None  # narrowing for type checkers
        eml_clamp = (
            float(self.eml_x_clamp)
            if self.eml_x_clamp is not None
            else float('inf')
        )
        # Triton kernel needs contiguous tensors; the .transpose(1,2) above
        # makes q/k/v non-contiguous, so .contiguous() here is required.
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        if self.use_sparse:
            assert _triton_pure_rrt_attention_sparse is not None  # narrowing
            y = _triton_pure_rrt_attention_sparse(
                q, k, v,
                eml_clamp=eml_clamp,
                BLOCK_M=self.kernel_block_m,
                BLOCK_N=self.kernel_block_n,
                bound=self.sparse_bound,
            )
        else:
            y = _triton_pure_rrt_attention(
                q, k, v,
                eml_clamp=eml_clamp,
                BLOCK_M=self.kernel_block_m,
                BLOCK_N=self.kernel_block_n,
            )
        # See TECH DEBT comment above: this drops output channels, not
        # per-edge mu entries.  Acceptable for the MVP; not physically
        # equivalent to the PyTorch reference's attn_dropout(mu).
        y = self.attn_dropout(y)
        return y

    def pop_sparsity_stats(self) -> tuple[int, int]:
        """Return ``(severed, total)`` accumulated since the last call,
        then reset the running counters to zero.

        * ``severed``: causally-valid eta entries that the EML operator
          drove to *exact* 0 (the chronology penalty ln(i-j) overwhelmed
          the semantic signal exp(QK^T / sqrt(d)) for that pair).
        * ``total``:   causally-valid entries seen in the same window
          (i.e., the size of the lower-triangle including diagonal,
          summed over batch, heads, and forward passes).

        The ratio ``severed / total`` is the engine's "natural sparsity"
        and is the number ``benchmarks.py`` plots vs step.
        """
        severed, total = self._sparsity_zeros, self._sparsity_total
        self._sparsity_zeros = 0
        self._sparsity_total = 0
        return severed, total
