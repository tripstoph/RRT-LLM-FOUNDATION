"""
RRT Sparse Attention — the LBM-to-RRT Dictionary for Transformers
=================================================================

PyTorch behavioural prototype that lifts the Layer-1 dual-bath cost
``C_uv = L_uv + D_uv`` (Definitions 3.1–3.4 of
``cjanke_relational-reality-theory.md``) onto the per-head, post-softmax
attention matrix and enforces **Theorem 2.6** at the substrate level via
three mechanisms:

* **Severance**:   hard-mask edges where ``C_uv >= C_MAX``.
* **Decoherence**: per-edge dropout probability ramped in
                   ``[C_DECOH_START, C_MAX]``  (only when ``training``).
* **Conservation**: re-normalise each attention row so probability mass
                    is preserved after severance + decoherence.

The shatter limit ``C_MAX = 49/50`` is **imported** from
``rrt_discrete_graph.C_MAX`` (Postulate 3.8 / Remark 3.8.1: not a tunable
parameter, fixed by the baryonic motif window).

LBM dictionary
--------------

Notation: ``A`` is the post-softmax causal attention matrix of one head,
shape ``(B, H, T, T)``, ``A[..., u, :]`` sums to 1 along the last dim.

* **Load (Definition 3.1 analogue)**: Rényi-2 effective-degree mirror.

      soft_deg(u) = 1 / sum_j A[u, j]^2     in  [1, T]
      L_uv        = (soft_deg(u) + soft_deg(v)) / (2 * T)

  Computed on the **full** ``A`` (diagonal kept — self-attention is real
  local congestion on the node).

* **Isolation (Definition 3.3 analogue)**: Ruzicka soft-Jaccard with the
  *sum-to-1 shortcut*. Let ``A_strip`` be ``A`` with the diagonal zeroed
  (Definition 3.2: stripped neighbourhood — a node cannot be its own
  shared witness). With ``s_u = sum_j A_strip[u, j]`` (residual mass)::

      min_sum = sum_j min(A_strip[u, j], A_strip[v, j])
      max_sum = (s_u + s_v) - min_sum      # algebraic, not re-reduced
      J_soft  = min_sum / max_sum
      D_uv    = 1 - J_soft

  Reduces exactly to discrete stripped-Jaccard when ``A`` is the {0,1}
  indicator of an unweighted graph.

Memory complexity warning  —  O(T^3) prototype regime
-----------------------------------------------------

The Ruzicka step materialises ``(B, H, T, T, T)`` in VRAM. For
``(B=8, H=6, T=256)`` in float32 this is ≈3 GB and runs fine on consumer
hardware; for ``T=1024`` it is ≈194 GB and OOMs immediately.

This is the **PyTorch behavioural prototype**. The production form
fuses the Ruzicka similarity into a FlashAttention-style Triton kernel
that streams the T×T×T reduction with O(T²) memory; this file does not.
**Do not raise block_size above 256 in this prototype.** The
``CausalSelfAttention`` hook in ``model.py`` hard-asserts this bound
whenever ``engine != 'dense'``.

The sum-to-1 shortcut halves the *compute* of the Ruzicka step (no
second broadcasted reduction for ``max_sum``) but does NOT remove the
cubic intermediate — eliminating the cubic is a kernel-fusion job, not
a math job.

Public surface
--------------

* :data:`C_MAX`              — re-exported from ``rrt_discrete_graph``.
* :data:`C_DECOH_START`      — start of the decoherence ramp (default 0.95).
* :data:`P_MAX_DEFAULT`      — max decoherence dropout probability.
* :data:`MAX_BLOCK_SIZE`     — hard prototype cap (256).
* :func:`compute_load`       — L_uv tensor on full A.
* :func:`compute_isolation_jaccard` — soft-Jaccard D_uv tensor on stripped A.
* :func:`compute_isolation_cosine`  — cosine D_uv (sanity track).
* :func:`strip_diagonal`     — zero-diagonal helper.
* :func:`apply`              — single entry point used by model.py.
* :class:`LandauerLedger`    — running bit-erasure accountant.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch

# --- Import C_MAX from the Layer-1 audit (single source of truth) ------------

try:
    from rrt_discrete_graph import C_MAX as _C_MAX_REF
except ImportError:
    _here = Path(__file__).resolve()
    for _root in (_here.parent, _here.parent.parent, _here.parent.parent.parent):
        if (_root / "rrt_discrete_graph.py").is_file():
            sys.path.insert(0, str(_root))
            break
    from rrt_discrete_graph import C_MAX as _C_MAX_REF  # noqa: E402

C_MAX: float = _C_MAX_REF
"""Universal capacity / shatter limit (Postulate 3.8). 49/50, NEVER tuned."""

C_DECOH_START: float = 0.95
"""Start of the decoherence dropout ramp. Engineering knob, not theory-locked."""

P_MAX_DEFAULT: float = 0.5
"""Maximum per-edge decoherence dropout probability at C_uv = C_MAX."""

MAX_BLOCK_SIZE: int = 256
"""Hard prototype regime cap. Bypassing requires a fused Triton kernel."""

EPS: float = 1e-12
"""Numerical guard for divisions."""


# --- Landauer Ledger ----------------------------------------------------------


@dataclass
class LandauerLedger:
    """Running totals of bits erased by Severance and Decoherence.

    Each severed directional edge erases one bit of distinguishability
    (the edge-exists vs edge-doesn't-exist distinction). Each Bernoulli
    decoherence drop erases :math:`H_2(p) = -p \\log_2 p - (1-p)\\log_2(1-p)`
    bits of channel-direction information.

    Counters are CPU floats so the eval loop can read them cheaply; they
    are *cumulative* and monotonically non-decreasing across the whole
    training run.
    """

    bits_severed: float = 0.0
    bits_decohered: float = 0.0
    edges_seen: float = 0.0
    edges_severed: float = 0.0
    severed_per_layer: dict[int, float] = field(default_factory=dict)
    edges_per_layer: dict[int, float] = field(default_factory=dict)

    def update(
        self,
        *,
        block_id: int,
        keep_mask: torch.Tensor,
        causal_mask: torch.Tensor,
        decoherence_entropy_bits: Optional[torch.Tensor] = None,
    ) -> None:
        """Accumulate one forward pass.

        Args:
            block_id: Transformer block index (for per-layer breakdown).
            keep_mask: 1.0 where the edge survives, 0.0 where severed.
                Shape (B, H, T, T). Already detached from autograd.
            causal_mask: 1.0 for valid (un-masked) edges, 0.0 for the
                strict upper triangle. Used so the "edges seen" count
                does not include the causal mask's structural zeros.
            decoherence_entropy_bits: per-edge entropy of the decoherence
                Bernoulli (in bits). Pass None outside training.
        """
        with torch.no_grad():
            valid = causal_mask.to(keep_mask.dtype)
            edges_valid = valid.sum().item()
            severed = ((1.0 - keep_mask) * valid).sum().item()

            self.bits_severed += float(severed)
            self.edges_seen += float(edges_valid)
            self.edges_severed += float(severed)

            self.severed_per_layer[block_id] = (
                self.severed_per_layer.get(block_id, 0.0) + float(severed)
            )
            self.edges_per_layer[block_id] = (
                self.edges_per_layer.get(block_id, 0.0) + float(edges_valid)
            )

            if decoherence_entropy_bits is not None:
                self.bits_decohered += float(
                    (decoherence_entropy_bits * valid).sum().item()
                )

    def snapshot(self) -> dict[str, float]:
        """Cheap JSON-friendly dict for the train-loop eval print."""
        global_sparsity = (
            self.edges_severed / self.edges_seen if self.edges_seen > 0 else 0.0
        )
        per_layer_sparsity = {
            blk: (self.severed_per_layer[blk] / self.edges_per_layer[blk])
            if self.edges_per_layer.get(blk, 0.0) > 0
            else 0.0
            for blk in sorted(self.severed_per_layer)
        }
        return {
            "bits_severed": self.bits_severed,
            "bits_decohered": self.bits_decohered,
            "edges_seen": self.edges_seen,
            "edges_severed": self.edges_severed,
            "global_sparsity": global_sparsity,
            "per_layer_sparsity": per_layer_sparsity,
        }

    def reset(self) -> None:
        self.bits_severed = 0.0
        self.bits_decohered = 0.0
        self.edges_seen = 0.0
        self.edges_severed = 0.0
        self.severed_per_layer.clear()
        self.edges_per_layer.clear()


# --- Dictionary primitives ----------------------------------------------------


def strip_diagonal(A: torch.Tensor) -> torch.Tensor:
    """Return a copy of ``A`` with the last-two-dim diagonal zeroed.

    Implements Definition 3.2 stripped neighbourhoods for the
    Isolation/Jaccard track. ``A`` must have shape ``(..., T, T)``.
    """
    T = A.size(-1)
    eye = torch.eye(T, dtype=A.dtype, device=A.device)
    return A * (1.0 - eye)


def compute_load(A: torch.Tensor) -> torch.Tensor:
    """Soft Load tensor (Definition 3.1 analogue).

    ``A``: ``(B, H, T, T)`` post-softmax. Rows must sum to 1.
    Returns ``L`` of the same shape, in ``[1/T, 1]``.

    Uses the **full** ``A`` (the diagonal is NOT stripped): a token's
    self-attention is real local congestion on the node.
    """
    T = A.size(-1)
    sq_norm = (A * A).sum(dim=-1)                          # (B, H, T)
    soft_deg = 1.0 / sq_norm.clamp_min(EPS)                # (B, H, T)
    L = 0.5 * (soft_deg.unsqueeze(-1) + soft_deg.unsqueeze(-2)) / float(T)
    return L


def compute_isolation_jaccard(A_strip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Soft-Jaccard (Ruzicka) Isolation (Definition 3.3 analogue).

    ``A_strip``: diagonal-zeroed attention, shape ``(B, H, T, T)``.

    Returns ``(J_soft, D)`` where ``D = 1 - J_soft``. Uses the sum-to-1
    shortcut for the denominator and an algebraic per-edge correction
    so the stripped neighbourhoods of Definition 3.2 are honoured at
    BOTH endpoints, not just the self-loop::

        N'(u) = N(u) \\ {v},   N'(v) = N(v) \\ {u}.

    The single cubic intermediate ``(B, H, T, T, T)`` is the prototype-
    regime memory bomb (see module docstring).

    Identity used: for non-negative ``A_strip`` with zero diagonal, the
    only contributions to the j=u and j=v terms of the diagonal-only
    Ruzicka sums are ``min = 0`` (so ``min_sum`` already matches the
    per-edge form) and ``max = A_strip[v, u] + A_strip[u, v]`` (which is
    what we subtract to recover ``max_sum_per_edge``).
    """
    s = A_strip.sum(dim=-1)                                # (B, H, T)
    min_sum = torch.minimum(
        A_strip.unsqueeze(-2),                             # (B, H, T, 1, T)
        A_strip.unsqueeze(-3),                             # (B, H, 1, T, T)
    ).sum(dim=-1)                                          # (B, H, T, T)

    # Sum-to-1 shortcut for max_sum_diag_only.
    max_sum_diag = (s.unsqueeze(-1) + s.unsqueeze(-2)) - min_sum

    # Per-edge correction: also strip v from u's support and u from v's,
    # as in Definition 3.2. min_sum needs no correction (non-negative +
    # zero diagonal makes the j in {u, v} terms vanish already).
    A_T = A_strip.transpose(-1, -2)
    max_sum = max_sum_diag - A_strip - A_T

    # Mirror the Layer-1 audit (rrt_discrete_graph.jaccard_overlap):
    # when the stripped union is empty (max_sum ~ 0), the edge has no
    # third-party witnesses to be over/under-shared with, so J := 1
    # (D := 0).  This is the only theory-correct way to handle the
    # one-token causal window (row 0) and any other degenerate case.
    empty = max_sum < EPS
    J_soft = torch.where(
        empty,
        torch.ones_like(min_sum),
        min_sum / max_sum.clamp_min(EPS),
    )
    D = 1.0 - J_soft
    return J_soft, D


def compute_isolation_cosine(A_strip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine-similarity Isolation (sanity track — never used to sever).

    Computed on the same stripped tensor as ``compute_isolation_jaccard``
    so the two diagnostics are directly comparable.
    """
    norms = A_strip.norm(dim=-1).clamp_min(EPS)            # (B, H, T)
    J_cos = (A_strip @ A_strip.transpose(-1, -2)) / (
        norms.unsqueeze(-1) * norms.unsqueeze(-2)
    )
    D_cos = 1.0 - J_cos
    return J_cos, D_cos


def causal_mask_like(A: torch.Tensor) -> torch.Tensor:
    """Lower-triangular mask matching ``A``'s last two dims (1=valid, 0=masked)."""
    T = A.size(-1)
    return torch.tril(torch.ones(T, T, dtype=A.dtype, device=A.device)).expand_as(A)


# --- Theorem 2.6 entry point --------------------------------------------------


def apply(
    A: torch.Tensor,
    *,
    mode: str = "shadow",
    ledger: Optional[LandauerLedger] = None,
    block_id: int = 0,
    base_p: float = 0.0,
    p_max: float = P_MAX_DEFAULT,
    training: bool = False,
    c_max: float = C_MAX,
    c_decoh_start: float = C_DECOH_START,
    log_cosine: bool = True,
) -> torch.Tensor:
    """Run the RRT dictionary on a post-softmax attention matrix.

    Args:
        A: ``(B, H, T, T)`` post-softmax, causal-masked attention. Rows
            already sum to 1.0 along the last dim (the structural-zero
            entries in the upper triangle contribute 0 to the sum).
        mode: ``'shadow'`` to compute statistics and update the ledger
            **without modifying A**; ``'rrt'`` to apply severance +
            decoherence + conservation.
        ledger: optional :class:`LandauerLedger`; updated in place.
        block_id: transformer block index for per-layer accounting.
        base_p: floor of the decoherence dropout ramp (typically the
            existing ``config.dropout`` value).
        p_max: cap of the decoherence dropout ramp at ``C_uv = c_max``.
        training: only sample the Bernoulli decoherence mask when True.
        c_max: shatter limit (defaults to imported ``C_MAX``).
        c_decoh_start: start of the decoherence ramp.
        log_cosine: when True, also compute ``D_cos`` as a sanity track.

    Returns:
        The (possibly modified) attention tensor. In ``'shadow'`` mode
        the input is returned unchanged. In ``'rrt'`` mode rows still
        sum exactly to 1.0 (modulo float ULPs).
    """
    if A.dim() != 4:
        raise ValueError(f"expected A of shape (B, H, T, T), got {tuple(A.shape)}")
    if A.size(-1) != A.size(-2):
        raise ValueError(f"attention must be square; got {tuple(A.shape)}")
    if A.size(-1) > MAX_BLOCK_SIZE:
        raise ValueError(
            f"rrt_attention prototype is capped at T <= {MAX_BLOCK_SIZE} "
            f"(got T={A.size(-1)}). The Ruzicka step materialises a "
            f"(B, H, T, T, T) tensor in VRAM and will OOM above this; "
            f"see module docstring for the production-kernel path."
        )
    if mode not in ("shadow", "rrt"):
        raise ValueError(f"unknown mode {mode!r}; expected 'shadow' or 'rrt'")

    # Cost field is mask-data only: no gradient ever flows through it
    # (straight-through estimator). Computing under no_grad saves
    # memory on the cubic intermediate.
    with torch.no_grad():
        A_strip = strip_diagonal(A)
        L = compute_load(A)                                # diagonal kept for L
        J_soft, D = compute_isolation_jaccard(A_strip)     # diagonal stripped for D
        C = L + D

        if log_cosine:
            _, _D_cos = compute_isolation_cosine(A_strip)  # logged via hooks, unused here
            # we don't attach _D_cos to the ledger now; rrt_shadow_report computes
            # it on demand. This keeps the hot path lean.

        keep = (C < c_max).to(A.dtype)                     # 1=alive, 0=severed
        c_mask = causal_mask_like(A)
        keep = keep * c_mask                               # never resurrect the upper triangle

        # Decoherence ramp (only sampled during training)
        decoherence_keep: Optional[torch.Tensor] = None
        decoherence_entropy_bits: Optional[torch.Tensor] = None
        if training and mode == "rrt":
            ramp = ((C - c_decoh_start) / max(c_max - c_decoh_start, EPS)).clamp(0.0, 1.0)
            p_eff = base_p + (p_max - base_p) * ramp       # in [base_p, p_max]
            p_eff = p_eff * c_mask                         # no drop where causally masked
            decoherence_keep = torch.bernoulli(1.0 - p_eff).to(A.dtype)
            # Per-edge bit-cost = Shannon entropy of the Bernoulli that was rolled.
            p_clamped = p_eff.clamp(EPS, 1.0 - EPS)
            decoherence_entropy_bits = -(
                p_clamped * torch.log2(p_clamped)
                + (1.0 - p_clamped) * torch.log2(1.0 - p_clamped)
            )

        if ledger is not None:
            ledger.update(
                block_id=block_id,
                keep_mask=keep,
                causal_mask=c_mask,
                decoherence_entropy_bits=decoherence_entropy_bits,
            )

    if mode == "shadow":
        # Telemetry only — return A unchanged so the model sees standard softmax.
        return A

    # mode == 'rrt' — Theorem 2.6 intervention.
    # Both masks are detached (constants from autograd's POV).
    keep_const = keep.detach()
    if decoherence_keep is not None:
        keep_const = keep_const * decoherence_keep.detach()

    A_kept = A * keep_const
    row_mass = A_kept.sum(dim=-1, keepdim=True).clamp_min(EPS)
    A_out = A_kept / row_mass
    return A_out


__all__ = [
    "C_MAX",
    "C_DECOH_START",
    "P_MAX_DEFAULT",
    "MAX_BLOCK_SIZE",
    "EPS",
    "LandauerLedger",
    "strip_diagonal",
    "compute_load",
    "compute_isolation_jaccard",
    "compute_isolation_cosine",
    "causal_mask_like",
    "apply",
]
