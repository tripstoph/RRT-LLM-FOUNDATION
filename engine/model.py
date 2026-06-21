"""
Full definition of a GPT Language Model, all of it in this single file.
References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) huggingface/transformers PyTorch implementation:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt2/modeling_gpt2.py
"""

import math
import inspect
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch.nn import functional as F

import rrt_attention

class LayerNorm(nn.Module):
    """ LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False """

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)

class CausalSelfAttention(nn.Module):

    def __init__(self, config, block_id: int = 0, ledger: Optional["rrt_attention.LandauerLedger"] = None):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

        # RRT wiring (engine='dense' is bit-for-bit identical to the original path)
        self.engine = getattr(config, 'engine', 'dense')
        self.block_id = block_id
        self.ledger = ledger
        self.c_decoh_start = getattr(config, 'c_decoh_start', rrt_attention.C_DECOH_START)
        self.rrt_p_max = getattr(config, 'rrt_p_max', rrt_attention.P_MAX_DEFAULT)
        c_max_override = getattr(config, 'c_max_override', None)
        self.c_max = c_max_override if c_max_override is not None else rrt_attention.C_MAX

        # EML knob (only consulted when engine == 'eml')
        self.eml_x_clamp = getattr(config, 'eml_x_clamp', 20.0)

        # flash attention make GPU go brrrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        # The flash kernel never materialises the T x T attention matrix; RRT
        # and EML both need it.
        if self.engine != 'dense':
            self.flash = False
        if not self.flash:
            if self.engine == 'dense':
                print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            # causal mask to ensure that attention is only applied to the left in the input sequence
            self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

        # Proposition 1.2 / Axiom A5: relational distance y = (i - j), clamped
        # to 1 so the diagonal (a token attending to itself) takes ln(1) = 0
        # and pays *no* chronology penalty.  Strict-upper triangle is set to
        # 1 too -- it gets killed by the causal mask anyway, this just keeps
        # log() finite.  Buffer (not parameter): zero learnable cost.
        if self.engine == 'eml':
            T = config.block_size
            i_idx = torch.arange(T).view(T, 1)
            j_idx = torch.arange(T).view(1, T)
            y_dist = torch.clamp(i_idx - j_idx, min=1).to(torch.float32)
            self.register_buffer(
                "eml_log_dist",
                torch.log(y_dist).view(1, 1, T, T),
                persistent=False,
            )

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v  = self.c_attn(x).split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        if self.flash:
            # efficient attention using Flash Attention CUDA kernels
            y = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=self.dropout if self.training else 0, is_causal=True)
        elif self.engine == 'eml':
            # ------------------------------------------------------------------
            # Proposition 1.2 -- EML attention head.
            #
            #     W_ij = max( exp(x_ij) - ln(y_ij), 0 ),    x = QK^T / sqrt(d)
            #                                               y = (i - j) clamped >= 1
            #
            # The ln(y) penalty *is* the Arrow of Time: distant tokens are
            # frozen out by default; semantically strong matches break through
            # because exp grows faster than ln.  No learned positional
            # embedding is involved -- chronology is generated here.
            # ------------------------------------------------------------------
            T_seq = q.size(-2)
            signal = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            # Promote to fp32 around the non-linearity: exp() is the only place
            # the EML operator can blow up under autocast, and the clamp is
            # picked so exp(signal.clamp(max=20)) ~ 5e8 sits well inside fp32.
            signal_f = signal.float()
            if self.eml_x_clamp is not None:
                signal_f = signal_f.clamp(max=self.eml_x_clamp)
            log_y = self.eml_log_dist[:, :, :T_seq, :T_seq]
            W = torch.exp(signal_f) - log_y                # (B, nh, T, T) fp32
            # Causal mask: send the strict-upper triangle to -1 so ReLU kills
            # it.  -1 < 0 < min surviving W, so this is faithful to the spec.
            causal = self.bias[:, :, :T_seq, :T_seq]
            W = W.masked_fill(causal == 0, -1.0)
            W = torch.relu(W)
            row_mass = W.sum(dim=-1, keepdim=True)
            # If a row is entirely severed (can happen at init for distant
            # rows where exp(small) - ln(big) < 0 for every j), fall back to
            # uniform attention over the causally-valid positions so the
            # gradient signal is non-degenerate.  In practice this fallback
            # vanishes within a few hundred steps.
            empty = row_mass <= 0
            if empty.any():
                fallback = causal / causal.sum(dim=-1, keepdim=True).clamp_min(1.0)
                W = torch.where(empty.expand_as(W), fallback, W)
                row_mass = W.sum(dim=-1, keepdim=True)
            att = (W / row_mass.clamp_min(1e-8)).to(signal.dtype)
            att = self.attn_dropout(att)
            y = att @ v
        else:
            # manual implementation of attention
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            if self.engine == 'rrt':
                # Theorem 2.6 intervention: severance + decoherence + conservation.
                # The decoherence ramp's floor is base_p = self.dropout, so it
                # subsumes the role of attn_dropout (which is therefore skipped).
                att = rrt_attention.apply(
                    att,
                    mode='rrt',
                    ledger=self.ledger,
                    block_id=self.block_id,
                    base_p=self.dropout,
                    p_max=self.rrt_p_max,
                    training=self.training,
                    c_max=self.c_max,
                    c_decoh_start=self.c_decoh_start,
                )
            elif self.engine == 'shadow':
                # Telemetry only: observe the dense forward. apply(..., mode='shadow')
                # returns att unchanged, so standard attn_dropout still runs after.
                rrt_attention.apply(
                    att,
                    mode='shadow',
                    ledger=self.ledger,
                    block_id=self.block_id,
                    base_p=self.dropout,
                    p_max=self.rrt_p_max,
                    training=self.training,
                    c_max=self.c_max,
                    c_decoh_start=self.c_decoh_start,
                )
                att = self.attn_dropout(att)
            else:
                att = self.attn_dropout(att)
            y = att @ v # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y

class MLP(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class RRT_MLP(nn.Module):
    """Feed-forward block with the L^n fidelity activation (Theorem 5.10).

    Replaces the GELU non-linearity in the standard nanoGPT MLP with::

        mu(eta) = eta / (1 + eta^n)^(1/n),    eta = |x|
        out     = x * mu(eta)

    with the critical backbone dimension ``n = 1.25`` from Postulate 4.10.

    Behaviour summary:
      * Small |x|:  mu(eta) ~ eta  =>  out ~ sign(x)*x^2  (Landauer toe,
        Lemma 5.13: fidelity is linear in the SNR).
      * Large |x|:  mu(eta) -> 1   =>  out ~ x            (Lemma 5.12:
        the gate saturates and the network passes the signal through
        unchanged once the SNR is undeniable).

    Unlike GELU, this gate is sign-preserving: a large *negative* signal
    is passed through at full strength too -- the gate cares about
    Signal-to-Noise, not about positivity. This is the key physical
    difference from a standard gated linear unit.
    """

    def __init__(self, config):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)
        # n is a single buffer (not learnable): the universal critical
        # exponent of Postulate 4.10.  We keep it on the model so
        # state_dict round-trips, but it never receives a gradient.
        n = float(getattr(config, 'rrt_mlp_n', 1.25))
        self.register_buffer("n", torch.tensor(n), persistent=False)
        # Small eps inside the power keeps the gradient of eta^n finite
        # at eta = 0 (otherwise eta^(n-1) for n<1 would blow up; n=1.25 is
        # fine but we'd rather not depend on that).
        self.eps = 1e-8

    def forward(self, x):
        x = self.c_fc(x)
        eta = x.abs() + self.eps
        # Promote the non-linearity to fp32: pow() under autocast can lose
        # a bit of accuracy on the toe; this is a small per-block cost.
        eta_f = eta.float()
        n = float(self.n)
        mu = eta_f / (1.0 + eta_f.pow(n)).pow(1.0 / n)
        x = x * mu.to(x.dtype)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


_MLP_TYPES = {
    'gelu': MLP,
    'rrt':  RRT_MLP,
}


class Block(nn.Module):

    def __init__(self, config, block_id: int = 0, ledger: Optional["rrt_attention.LandauerLedger"] = None):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        engine = getattr(config, 'engine', 'dense')
        if engine == 'grassmann':
            # Lazy import: rrt_grassmann pulls in rrt_attention, which is
            # already loaded by the top-level import, so this is cheap.
            from rrt_grassmann import CausalGrassmannFlow
            self.attn = CausalGrassmannFlow(config, block_id=block_id, ledger=ledger)
        elif engine == 'pure_rrt':
            # Softmax-free relational router: EML freeze-out + L^n
            # fidelity gate, no row normalisation.  Lives in its own
            # module so the math is legible at a glance.
            from rrt_pure_attention import PureRRTAttention
            self.attn = PureRRTAttention(config, block_id=block_id, ledger=ledger)
        else:
            self.attn = CausalSelfAttention(config, block_id=block_id, ledger=ledger)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        mlp_cls = _MLP_TYPES[getattr(config, 'mlp', 'gelu')]
        self.mlp = mlp_cls(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x

@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster

    # RRT engine knobs. Defaults preserve original dense behaviour exactly.
    engine: str = 'dense'                 # {'dense','shadow','rrt','eml','grassmann','pure_rrt'}
    c_decoh_start: float = 0.95           # decoherence ramp start (engineering knob)
    rrt_p_max: float = 0.5                # max decoherence dropout at C = C_MAX
    c_max_override: Optional[float] = None  # diagnostic only; None => use rrt_attention.C_MAX

    # EML-attention knobs (Proposition 1.2 / Axiom A5).
    # The semantic signal x = QK^T / sqrt(d) is clamped before exp(x) to keep
    # the EML operator finite under fp16/bf16 autocast.  Set to None to disable
    # the clamp entirely (only safe in pure fp32). 20.0 gives exp(x) < 5e8,
    # well inside fp32 and just above the fp16 ceiling (the exp is itself
    # promoted to fp32 inside the EML branch, so 20.0 is the practical cap).
    eml_x_clamp: Optional[float] = 20.0

    # MLP non-linearity selection.
    #   'gelu' : standard nanoGPT (default; bit-identical to upstream)
    #   'rrt'  : L^n fidelity activation, Theorem 5.10 + Postulate 4.10
    mlp: str = 'gelu'
    # Critical backbone exponent for the RRT MLP (Postulate 4.10).
    rrt_mlp_n: float = 1.25

    # Grassmann-engine knobs (see rrt_grassmann.py).  Ignored unless
    # engine='grassmann'.  Defaults mirror the prompt: r=16 reduced dim,
    # multi-scale offsets {1, 2, 4, 8, 16, 32}.  The L^n gate inside the
    # grassmann block reuses rrt_mlp_n above.
    grassmann_r: int = 16
    grassmann_offsets: tuple = (1, 2, 4, 8, 16, 32)

    # Pure-RRT Triton kernel knobs (see rrt_pure_kernel.py).  Ignored
    # unless engine='pure_rrt'.
    #   'auto'    : use Triton on CUDA when the kernel module is
    #               importable; fall back to PyTorch otherwise.
    #   'triton'  : require the Triton kernel (raise on CPU / no triton).
    #   'pytorch' : force the PyTorch reference path.  The kernel cannot
    #               materialise eta in HBM, so native EML freeze-out
    #               telemetry (model.collect_eml_sparsity) is only
    #               populated under 'pytorch'; pick this mode for any
    #               run that needs the sparsity plot.
    pure_rrt_kernel: str = 'auto'
    pure_rrt_block_m: int = 64
    pure_rrt_block_n: int = 64
    # Block-sparse admissibility kernel (see rrt_pure_kernel.py
    # PureRRTKernelSparseFn).  When True, a pre-pass kernel computes per-row
    # Q/K norms, derives an upper bound on s_ij = q.k/sqrt(d) per (Q-tile,
    # K-tile) pair, compares it to the lower bound on log_y in that tile,
    # and skips provably-dead tiles in both forward and backward.  No
    # numerical change relative to the dense kernel (skipped tiles are
    # guaranteed to contribute exactly zero), just FLOP savings.
    #   pure_rrt_sparse_bound :
    #     'l2'   : Cauchy-Schwarz ||q||_2 * ||k||_2 / sqrt(d) -- tight
    #     'linf' : sqrt(d) * ||q||_inf * ||k||_inf -- looser, fewer skips
    pure_rrt_sparse: bool = False
    pure_rrt_sparse_bound: str = 'l2'

    def __post_init__(self):
        if self.engine not in ('dense', 'shadow', 'rrt', 'eml', 'grassmann', 'pure_rrt'):
            raise ValueError(
                f"engine must be one of 'dense', 'shadow', 'rrt', 'eml', "
                f"'grassmann', 'pure_rrt'; got {self.engine!r}"
            )
        if self.mlp not in ('gelu', 'rrt'):
            raise ValueError(
                f"mlp must be one of 'gelu', 'rrt'; got {self.mlp!r}"
            )
        if self.pure_rrt_kernel not in ('auto', 'triton', 'pytorch'):
            raise ValueError(
                f"pure_rrt_kernel must be one of 'auto', 'triton', 'pytorch'; "
                f"got {self.pure_rrt_kernel!r}"
            )
        if self.pure_rrt_sparse_bound not in ('l2', 'linf'):
            raise ValueError(
                f"pure_rrt_sparse_bound must be one of 'l2', 'linf'; "
                f"got {self.pure_rrt_sparse_bound!r}"
            )
        # The T^3 prototype cap only applies to the soft-Jaccard cost field
        # (shadow / rrt).  EML attention is O(T^2), no cap needed.
        if self.engine in ('shadow', 'rrt') and self.block_size > rrt_attention.MAX_BLOCK_SIZE:
            raise ValueError(
                f"engine={self.engine!r} requires block_size <= {rrt_attention.MAX_BLOCK_SIZE} "
                f"(got block_size={self.block_size}). The Ruzicka soft-Jaccard step "
                f"materialises a (B, H, T, T, T) intermediate in VRAM and will OOM above "
                f"this in the prototype; see rrt_attention.py docstring for the production "
                f"fused-kernel path."
            )

class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        # Shared Landauer Ledger: all attention blocks write into the same
        # accountant so we can produce a single repo-wide bit-erasure receipt
        # (per-layer breakdown is keyed by block_id inside the ledger).
        self.ledger = rrt_attention.LandauerLedger()

        # Proposition 1.2 / Axiom A5: whenever the engine generates its
        # own chronology inside the attention head (EML's ln(i-j) penalty
        # is also reused by pure_rrt), the learned positional embedding
        # is not just unused -- it is conceptually redundant. We omit it
        # entirely for those engines.  The Grassmann engine has no
        # native chronology, so it keeps wpe.
        modules = dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            h = nn.ModuleList([
                Block(config, block_id=i, ledger=self.ledger)
                for i in range(config.n_layer)
            ]),
            ln_f = LayerNorm(config.n_embd, bias=config.bias),
        )
        if config.engine not in ('eml', 'pure_rrt'):
            modules['wpe'] = nn.Embedding(config.block_size, config.n_embd)
        self.transformer = nn.ModuleDict(modules)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # with weight tying when using torch.compile() some warnings get generated:
        # "UserWarning: functional_call was passed multiple values for tied weights.
        # This behavior is deprecated and will be an error in future versions"
        # not 100% sure what this is, so far seems to be harmless. TODO investigate
        self.transformer.wte.weight = self.lm_head.weight # https://paperswithcode.com/method/weight-tying

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02/math.sqrt(2 * config.n_layer))

        # report number of parameters
        print("number of parameters: %.2fM" % (self.get_num_params()/1e6,))

    def collect_eml_sparsity(self) -> dict:
        """Pop and aggregate native EML freeze-out telemetry across all
        ``PureRRTAttention`` blocks (engine='pure_rrt' only).

        Return shape mirrors ``rrt_attention.LandauerLedger.snapshot()``
        so ``benchmarks.py`` can use a single code path::

            {
              "global_sparsity":    float,           # severed / total
              "per_layer_sparsity": {layer_id: frac, ...},
              "bits_severed":       float,           # cumulative count
              "bits_decohered":     0.0,             # not applicable
            }

        Each call resets the per-layer running counters; the
        ``bits_severed`` field accumulates across calls (it is the
        running total of severed edges across the model's lifetime).
        Engines that have no PureRRTAttention block return an all-zero
        snapshot, identical to the dense baseline -- which is exactly
        right: dense softmax has no concept of "severed" edges.
        """
        # Lazy import to keep model.py independent of rrt_pure_attention
        # for engines that don't need it.
        try:
            from rrt_pure_attention import PureRRTAttention
        except ImportError:  # pragma: no cover -- module is in the same dir
            PureRRTAttention = None  # type: ignore[assignment]

        if not hasattr(self, '_eml_bits_severed_cum'):
            self._eml_bits_severed_cum = 0.0

        per_layer: dict[int, float] = {}
        total_severed = 0
        total_total = 0
        if PureRRTAttention is not None:
            for i, block in enumerate(self.transformer.h):
                attn = block.attn
                if isinstance(attn, PureRRTAttention):
                    severed, total = attn.pop_sparsity_stats()
                    per_layer[i] = (severed / total) if total > 0 else 0.0
                    total_severed += severed
                    total_total += total

        self._eml_bits_severed_cum += float(total_severed)
        global_sparsity = (total_severed / total_total) if total_total > 0 else 0.0
        # telemetry_available is False when total_total == 0, which means
        # either (a) the model has no PureRRTAttention blocks, or (b) it
        # has them but they ran the Triton kernel path (which cannot
        # materialise eta and therefore cannot count freeze-outs without
        # defeating its own purpose).  Downstream readers (benchmarks,
        # sparsity plots) should treat this as "no data" rather than
        # "0 % sparse".
        return {
            "global_sparsity":    global_sparsity,
            "per_layer_sparsity": per_layer,
            "bits_severed":       self._eml_bits_severed_cum,
            "bits_decohered":     0.0,
            "telemetry_available": total_total > 0,
        }

    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding and 'wpe' in self.transformer:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"

        # forward the GPT model itself
        tok_emb = self.transformer.wte(idx) # token embeddings of shape (b, t, n_embd)
        if 'wpe' in self.transformer:
            pos = torch.arange(0, t, dtype=torch.long, device=device) # shape (t)
            pos_emb = self.transformer.wpe(pos) # position embeddings of shape (t, n_embd)
            x = self.transformer.drop(tok_emb + pos_emb)
        else:
            # EML engine: chronology is encoded by the attention head, not here.
            x = self.transformer.drop(tok_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :]) # note: using list [-1] to preserve the time dim
            loss = None

        return logits, loss

    def crop_block_size(self, block_size):
        # model surgery to decrease the block size if necessary
        # e.g. we may load the GPT2 pretrained model checkpoint (block size 1024)
        # but want to use a smaller block size for some smaller, simpler model
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        if 'wpe' in self.transformer:
            self.transformer.wpe.weight = nn.Parameter(self.transformer.wpe.weight[:block_size])
        for block in self.transformer.h:
            if hasattr(block.attn, 'bias'):
                block.attn.bias = block.attn.bias[:,:,:block_size,:block_size]

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
        override_args = override_args or {} # default to empty dict
        # only dropout can be overridden see more notes below
        assert all(k == 'dropout' for k in override_args)
        from transformers import GPT2LMHeadModel
        print("loading weights from pretrained gpt: %s" % model_type)

        # n_layer, n_head and n_embd are determined from model_type
        config_args = {
            'gpt2':         dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            'gpt2-medium':  dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            'gpt2-large':   dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            'gpt2-xl':      dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        print("forcing vocab_size=50257, block_size=1024, bias=True")
        config_args['vocab_size'] = 50257 # always 50257 for GPT model checkpoints
        config_args['block_size'] = 1024 # always 1024 for GPT model checkpoints
        config_args['bias'] = True # always True for GPT model checkpoints
        # we can override the dropout rate, if desired
        if 'dropout' in override_args:
            print(f"overriding dropout rate to {override_args['dropout']}")
            config_args['dropout'] = override_args['dropout']
        # create a from-scratch initialized minGPT model
        config = GPTConfig(**config_args)
        model = GPT(config)
        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, not a param

        # init a huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()

        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')] # ignore these, just a buffer
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # same, just the mask (buffer)
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla Linear
        # this means that we have to transpose these weights when we import them
        assert len(sd_keys_hf) == len(sd_keys), f"mismatched keys: {len(sd_keys_hf)} != {len(sd_keys)}"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t())
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])

        return model

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        # start with all of the candidate parameters
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameters that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't.
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {'params': decay_params, 'weight_decay': weight_decay},
            {'params': nodecay_params, 'weight_decay': 0.0}
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters")
        print(f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters")
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == 'cuda'
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas, **extra_args)
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    def estimate_mfu(self, fwdbwd_per_iter, dt):
        """ estimate model flops utilization (MFU) in units of A100 bfloat16 peak FLOPS """
        # first estimate the number of flops we do per iteration.
        # see PaLM paper Appendix B as ref: https://arxiv.org/abs/2204.02311
        N = self.get_num_params()
        cfg = self.config
        L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd//cfg.n_head, cfg.block_size
        flops_per_token = 6*N + 12*L*H*Q*T
        flops_per_fwdbwd = flops_per_token * T
        flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
        # express our flops throughput as ratio of A100 bfloat16 peak flops
        flops_achieved = flops_per_iter * (1.0/dt) # per second
        flops_promised = 312e12 # A100 GPU bfloat16 peak flops is 312 TFLOPS
        mfu = flops_achieved / flops_promised
        return mfu

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
        the sequence max_new_tokens times, feeding the predictions back into the model each time.
        Most likely you'll want to make sure to be in model.eval() mode of operation for this.
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
