"""RRT-Grassmann Linear-Time Flow -- an attention-free sequence mixer.

This module implements ``CausalGrassmannFlow``, a drop-in replacement for
``CausalSelfAttention`` that fuses two ideas:

1.  **Grassmann mixing via Plucker coordinates** (Zhang Chong,
    "Attention Is Not What You Need", arXiv:2512.19428v1, 2025):
    reduce each hidden state to a low-dim vector ``z_t in R^r``, form
    local pairs ``(z_t, z_{t-Delta})`` for a small set of offsets
    ``Delta in W``, and encode each pair by the wedge product
    ``p^Delta_t = z_t wedge z_{t-Delta}`` (the Plucker vector, of length
    ``r*(r-1)/2``).  No L x L attention matrix is ever materialised --
    compute is strictly ``O(L * |W| * r^2)``, i.e. **linear in sequence
    length** for fixed ``r`` and ``|W|``.

2.  **RRT thermodynamic severance** (Relational Reality Theory,
    Postulate 3.8 + Theorem 2.6): each Plucker pair is the substrate's
    own internal subspace.  If the dual-bath cost ``C = L + D`` exceeds
    the universal shatter limit ``C_MAX = 49/50``, the subspace shatters
    and we sever the connection (zero the Plucker vector for that
    offset and log one bit of erasure to the Landauer Ledger).

The mapping between paper and RRT (the bridge that motivates fusing them):

    Plucker norm ||p|| = ||z_t wedge z_{t-Delta}|| = sin(theta) in [0, 1]
                                                    (after unit-norming z)

That is *exactly* the RRT Isolation D ∈ [0, 1]:

  * aligned subspaces  -> ||p|| = 0  (full info overlap, no isolation)
  * orthogonal subspaces -> ||p|| = 1  (no shared witnesses, max isolation)

So we unit-normalise ``z`` before the wedge (the one deliberate departure
from the paper) and read off Isolation directly from the geometry.

Load (per pair) is the mean of the two endpoints' (causally) normalised
energies:

    L_pair = mean( e_t, e_{t-Delta} ),  e_t in [0, 1]

where ``e_t = ||z_raw_t||^2 / cummax(||z_raw||^2)[t]``.  Using ``cummax``
(running maximum up to and including position ``t``) is **strictly
causal**: perturbing ``x_{t+1}`` cannot change the normalisation at any
position ``<= t``.  See ``tests/test_rrt_grassmann.py`` variant (b) for
the regression that locks this choice in place.

Differences from the paper that are deliberate:

  * **Causal pairing**: the paper pairs ``(z_t, z_{t+Delta})`` (FUTURE);
    we pair with the past ``(z_t, z_{t-Delta})`` because nanoGPT is a
    decoder-only LM.
  * **Unit-normalised z before wedge**: makes ||p|| a bounded Isolation
    metric instead of an unbounded magnitude.
  * **Gated fusion replaced by RRT-GLU**: where the paper applies a
    sigmoid + concat gate, we apply the ``L^n`` fidelity activation
    (``n = 1.25``, Postulate 4.10) directly to the aggregated Plucker
    projection.  Sign-preserving, saturating, single-equation.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

import rrt_attention  # for LandauerLedger and the locked C_MAX import


EPS: float = 1e-8


class CausalGrassmannFlow(nn.Module):
    """O(T) causal sequence mixer built on Grassmann/Plucker flows.

    Drop-in replacement for ``CausalSelfAttention``: same call signature
    ``forward(x: (B, T, d)) -> (B, T, d)`` so the outer ``Block.forward``
    (residual add + LayerNorm) stays untouched.
    """

    def __init__(
        self,
        config,
        block_id: int = 0,
        ledger: Optional["rrt_attention.LandauerLedger"] = None,
    ):
        super().__init__()

        d = config.n_embd
        r = int(getattr(config, 'grassmann_r', 16))
        offsets = tuple(getattr(config, 'grassmann_offsets', (1, 2, 4, 8, 16, 32)))
        n_gate = float(getattr(config, 'rrt_mlp_n', 1.25))
        c_max_override = getattr(config, 'c_max_override', None)
        c_max = c_max_override if c_max_override is not None else rrt_attention.C_MAX

        if r < 2:
            raise ValueError(f"grassmann_r must be >= 2 (got {r})")
        if any(int(o) <= 0 for o in offsets):
            raise ValueError(f"grassmann_offsets must all be positive (got {offsets})")

        self.d = d
        self.r = r
        self.offsets = tuple(int(o) for o in offsets)
        self.plucker_dim = r * (r - 1) // 2
        self.c_max = float(c_max)
        self.block_id = int(block_id)
        self.ledger = ledger
        self.dropout = float(getattr(config, 'dropout', 0.0))

        # Two learned linear maps.  Note: no Q, K, V.
        bias = bool(getattr(config, 'bias', False))
        self.c_red = nn.Linear(d, r, bias=bias)
        self.c_plu = nn.Linear(self.plucker_dim, d, bias=bias)
        self.resid_dropout = nn.Dropout(self.dropout)

        # The (i, j) indices that pick out the strict upper triangle of
        # the r x r wedge matrix.  Persistent=False because the values
        # are deterministic from `r` -- no state to checkpoint.
        row_idx, col_idx = torch.triu_indices(r, r, offset=1).unbind(0)
        self.register_buffer("_wedge_row_idx", row_idx, persistent=False)
        self.register_buffer("_wedge_col_idx", col_idx, persistent=False)

        # The L^n fidelity exponent (Postulate 4.10).  Stored as a buffer
        # so state_dict round-trips, but never receives a gradient.
        self.register_buffer("n_gate", torch.tensor(n_gate), persistent=False)

    # ------------------------------------------------------------------
    # Internals (factored out for unit-testability)
    # ------------------------------------------------------------------

    def _causal_normalised_energy(self, z_raw: torch.Tensor) -> torch.Tensor:
        """Per-token normalised energy in [0, 1] -- strictly causal.

        Input:  ``z_raw`` of shape ``(B, T, r)``.
        Output: ``energy`` of shape ``(B, T)``.

        Implements ``e_t = ||z_raw_t||^2 / max_{s <= t} ||z_raw_s||^2``.
        Crucially uses ``cummax``, **not** ``max(-1)``: a global max would
        let ``x_{t+1}`` mutate ``e_t`` and silently break causality.
        """
        energy_raw = (z_raw * z_raw).sum(dim=-1)               # (B, T)
        running_max = energy_raw.cummax(dim=1)[0].clamp_min(EPS)
        return energy_raw / running_max

    def _wedge(self, z: torch.Tensor, z_past: torch.Tensor) -> torch.Tensor:
        """Plucker vector p = z wedge z_past, vectorised over (B, T).

        Inputs:  both shape ``(B, T, r)``.
        Output:  ``p`` of shape ``(B, T, P)`` where ``P = r*(r-1)/2``.

        ``p_ij(t) = z_t[i] * z_past_t[j] - z_t[j] * z_past_t[i]`` for ``i<j``.
        """
        outer = z.unsqueeze(-1) * z_past.unsqueeze(-2)         # (B, T, r, r)
        wedge_mat = outer - outer.transpose(-1, -2)
        return wedge_mat[..., self._wedge_row_idx, self._wedge_col_idx]

    def _rrt_glu(self, g: torch.Tensor) -> torch.Tensor:
        """L^n fidelity gate (Theorem 5.10) -- ``out = g * mu(|g|)``.

        Promotes the non-linearity to fp32 around ``pow()`` for stability
        under autocast, exactly like ``RRT_MLP``.
        """
        g_dtype = g.dtype
        eta = g.float().abs() + EPS
        n = float(self.n_gate)
        mu = eta / (1.0 + eta.pow(n)).pow(1.0 / n)
        return (g.float() * mu).to(g_dtype)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, d = x.size()
        assert d == self.d, f"expected n_embd={self.d}, got {d}"

        # 1. Reduce to R^r.  Two views: pre-normalised (for L) and
        #    unit-normalised (for D via the wedge).
        z_raw = self.c_red(x)                                  # (B, T, r)
        energy = self._causal_normalised_energy(z_raw)         # (B, T)
        z = z_raw / z_raw.norm(dim=-1, keepdim=True).clamp_min(EPS)

        # Accumulators, in fp32 to keep the per-offset sum precise.
        g_sum = torch.zeros(B, T, d, dtype=torch.float32, device=x.device)
        weight = torch.zeros(B, T, 1, dtype=torch.float32, device=x.device)

        # Per-position causal-validity gate, broadcast-compatible with
        # (B, T, 1).  Same for every batch element.
        positions = torch.arange(T, device=x.device)

        for delta in self.offsets:
            if delta >= T:
                # Whole sequence is shorter than this offset -> no valid pair.
                continue

            # Causal past via roll; zero the wraparound at positions < delta.
            z_past = torch.roll(z, shifts=delta, dims=1)
            energy_past = torch.roll(energy, shifts=delta, dims=1)
            if delta > 0:
                z_past = z_past.clone()
                z_past[:, :delta, :] = 0.0
                energy_past = energy_past.clone()
                energy_past[:, :delta] = 0.0

            # Plucker vector for this offset.
            p = self._wedge(z, z_past)                         # (B, T, P)

            # D in [0, 1] (since z, z_past are unit-norm or zero), fp32.
            D_pair = p.float().norm(dim=-1, keepdim=True)      # (B, T, 1)

            # L in [0, 1] (since energy is in [0, 1] for valid positions).
            L_pair = (0.5 * (energy + energy_past)).unsqueeze(-1).float()

            # Severance: zero the Plucker where C >= C_MAX.  Mask is
            # detached from autograd (boolean -> float), so it acts as
            # a straight-through gate on `p`.
            valid = (positions >= delta).view(1, T, 1).to(torch.float32).expand(B, -1, -1)
            keep = ((L_pair + D_pair) < self.c_max).to(torch.float32) * valid
            p_kept = p * keep.to(p.dtype)

            # Project to model space and accumulate.
            g_sum = g_sum + self.c_plu(p_kept).float()
            weight = weight + keep

            # Bit-erasure accounting: severed = valid_pairs * (1 - keep_among_valid).
            # The ledger only consumes shapes + sums, so (B, T, 1) is fine.
            if self.ledger is not None:
                self.ledger.update(
                    block_id=self.block_id,
                    keep_mask=keep.detach(),
                    causal_mask=valid.detach(),
                )

        # Average across surviving offsets.  weight==0 means "no valid
        # offset at this position" (only possible if every offset >= T,
        # which is impossible for delta in (1,2,4,8,16,32) and T >= 2).
        # We still clamp to avoid 0/0 if someone runs T=1.
        g = (g_sum / weight.clamp_min(1.0)).to(x.dtype)

        # 6. RRT-GLU gate (L^n fidelity), then residual dropout.
        g = self._rrt_glu(g)
        return self.resid_dropout(g)


__all__ = ["CausalGrassmannFlow", "EPS"]
