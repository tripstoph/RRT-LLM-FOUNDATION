"""Triton kernel for Pure RRT Fidelity Attention -- the softmax-free
relational router from ``rrt_pure_attention.py``, fused for HBM efficiency.

Phase 1 of the plan: forward-only kernel + reference-equivalence tests.
No autograd hookup yet (that is Phase 2).

Design contract (constants loader):
    * ``n`` (the L^n fidelity-gate exponent) is loaded once at module import
      from ``rrt_substrate_constants.json`` as a Python ``float`` and baked
      into every Triton launch as ``tl.constexpr``. It is not a learnable
      parameter. Missing JSON => RuntimeError.
    * ``log_y`` (the EML chronology penalty ln(i-j)) is computed *inside*
      the kernel from ``tl.arange`` tile indices and ``tl.log`` -- it is
      never read from HBM.  This is what unlocks O(N) memory: chronology
      is a kernel-internal property of *position*, not a learned tensor.
    * Causal mask is enforced as ``j <= i`` strictly; the strict-upper
      triangle never contributes to the accumulator.

The reference math (mirrored from rrt_pure_attention.py):

    s_ij  = (q_i . k_j) / sqrt(d),         then min(s, eml_clamp)
    eta_ij = max(exp(s_ij) - ln(max(i-j, 1)), 0)              # ReLU
    eta_ij = 0  where j > i                                    # causal
    mu_ij = eta_ij / (1 + eta_ij^n)^(1/n)                      # L^n gate, n=1.25
    y_i   = sum_j mu_ij * v_j

No softmax, no row reduction, no online normaliser -- every edge gates
independently against its own thermodynamic SNR.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Optional

import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Epistemic firewall: load n_backbone from rrt_substrate_constants.json.
# ---------------------------------------------------------------------------
_DEFAULT_SUBSTRATE_PATH = (
    Path(__file__).resolve().parent.parent / "rrt_substrate_constants.json"
)
_REGEN_HINT = (
    "python rrt_discrete_graph.py  "
    "# regenerates rrt_substrate_constants.json from the discrete substrate"
)


def load_substrate_constants(path: Optional[Path] = None) -> dict:
    """Load the RRT substrate constants. HARD-FAIL if missing.

    Resolution order:
        1. explicit ``path`` argument
        2. ``RRT_SUBSTRATE_CONSTANTS_PATH`` environment variable
        3. the repo-root default next to ``nanoGPT-master/``

    Raises
    ------
    RuntimeError
        If the JSON is missing, unreadable, or lacks ``n_backbone``.
        The continuous L^n geometry layer cannot run without the
        discrete-substrate output; we crash loudly rather than silently
        default to a baked-in constant (the user's explicit directive --
        the JSON is the umbilical cord between Layer 1 and Layer 2).
    """
    if path is None:
        env_path = os.environ.get("RRT_SUBSTRATE_CONSTANTS_PATH")
        path = Path(env_path) if env_path else _DEFAULT_SUBSTRATE_PATH
    else:
        path = Path(path)

    if not path.is_file():
        raise RuntimeError(
            "RRT epistemic firewall tripped: substrate constants file not "
            f"found at {path!s}. The continuous (n~1.25) layer cannot run "
            "without the discrete-graph output. Regenerate via:\n"
            f"  {_REGEN_HINT}\n"
            "or set RRT_SUBSTRATE_CONSTANTS_PATH to a valid JSON path."
        )
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"RRT epistemic firewall tripped: {path!s} is not valid JSON "
            f"({exc}). Regenerate via:\n  {_REGEN_HINT}"
        ) from exc

    if "n_backbone" not in data:
        raise RuntimeError(
            f"RRT epistemic firewall tripped: {path!s} is missing the "
            "'n_backbone' key (expected ~1.25 from Postulate 4.10). "
            f"Regenerate via:\n  {_REGEN_HINT}"
        )
    return data


# Module-import-time load -- crashes loudly if JSON is missing.
_SUBSTRATE: dict = load_substrate_constants()
N_BACKBONE: float = float(_SUBSTRATE["n_backbone"])
if not (1.0 < N_BACKBONE < 2.0):
    raise RuntimeError(
        f"RRT epistemic firewall tripped: n_backbone={N_BACKBONE} is "
        "outside the supercritical band 1 < n < 2 required by Postulate "
        f"4.10.  Regenerate via:\n  {_REGEN_HINT}"
    )
INV_N_BACKBONE: float = 1.0 / N_BACKBONE


# ---------------------------------------------------------------------------
# Forward kernel.
# ---------------------------------------------------------------------------
@triton.jit
def _fwd_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    sm_scale,
    eml_clamp,
    M,
    H,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    N_BACKBONE: tl.constexpr,
    INV_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IEEE: tl.constexpr,         # use input_precision="ieee" iff True (fp32 inputs)
):
    """One Q-tile per program_id(0); one (batch, head) per program_id(1)."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    q_base = Q_ptr + pid_b * stride_qb + pid_h * stride_qh
    k_base = K_ptr + pid_b * stride_kb + pid_h * stride_kh
    v_base = V_ptr + pid_b * stride_vb + pid_h * stride_vh
    o_base = O_ptr + pid_b * stride_ob + pid_h * stride_oh

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    m_mask = offs_m < M

    # Load Q in its native dtype so tl.dot can use tensor cores (HMMA for
    # fp16/bf16, TF32 for fp32 on Ampere).  We cast to fp32 ONLY inside
    # the EML math, where the exp / log / fractional pow would lose
    # precision otherwise.  The tl.dot accumulator is always fp32 even
    # when inputs are fp16, so no precision is lost in the dot itself.
    q_ptrs = q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    # Causal upper bound on j: only iterate K/V tiles whose first column is
    # <= last valid i in this Q-tile.  Saves ~half the work on the diagonal
    # block-row vs naive O(N^2) iteration.
    last_i_plus_1 = (pid_m + 1) * BLOCK_M
    n_end = ((last_i_plus_1 + BLOCK_N - 1) // BLOCK_N) * BLOCK_N

    for start_n in range(0, n_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        n_mask = offs_n < M

        k_ptrs = k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
        v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd

        k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)

        # s = (q @ k^T) * sm_scale.  For fp16/bf16 inputs, tl.dot uses
        # HMMA tensor cores (fp32 accumulator) -- the natural choice.
        # For fp32 inputs we request IEEE precision so the algorithm is
        # bit-comparable to torch.matmul(allow_tf32=False); the ReLU kink
        # at eta=0 amplifies TF32 noise into multi-percent output drift,
        # so the strict fp32 fidelity that the firewall tests demand
        # cannot be achieved through TF32.
        if IEEE:
            s = tl.dot(q, tl.trans(k), input_precision="ieee")
        else:
            s = tl.dot(q, tl.trans(k))
        s = s * sm_scale
        s = tl.minimum(s, eml_clamp)

        # ------ log_y computed ON THE FLY inside the tile ----------------
        # This is the core unlock: chronology is a kernel-internal function
        # of position, not a precomputed (T, T) HBM tensor.  Memory stays
        # O(N) (Q, K, V, O) instead of O(N^2) (the eml_log_dist buffer).
        diff = offs_m[:, None] - offs_n[None, :]
        diff_pos = tl.maximum(diff, 1).to(tl.float32)
        log_y = tl.log(diff_pos)

        # ------ EML chronology freeze-out --------------------------------
        eta = tl.exp(s) - log_y
        eta = tl.maximum(eta, 0.0)  # the ReLU; native sparsity lives here

        # Causal mask (j <= i) and bounds (skip OOB tail).  The future and
        # the padding both contribute exactly zero to the accumulator.
        causal = diff >= 0
        bounds = m_mask[:, None] & n_mask[None, :]
        eta = tl.where(causal & bounds, eta, 0.0)

        # ------ L^n fidelity gate ----------------------------------------
        # mu = eta / (1 + eta^N)^(1/N).  Implemented via exp/log so we
        # don't depend on tl.pow availability; the ``where`` guards against
        # log(0) = -inf propagating through exp() at exact-zero edges.
        eta_safe = tl.maximum(eta, 1e-30)
        eta_pow_n = tl.exp(N_BACKBONE * tl.log(eta_safe))
        eta_pow_n = tl.where(eta > 0.0, eta_pow_n, 0.0)
        denom = tl.exp(INV_N * tl.log(1.0 + eta_pow_n))
        mu = eta / denom

        # ------ Information transfer -------------------------------------
        # Cast mu back to V's native dtype so tl.dot uses tensor cores
        # (HMMA for fp16/bf16).  Accumulator stays fp32.
        if IEEE:
            acc += tl.dot(mu.to(v.dtype), v, input_precision="ieee")
        else:
            acc += tl.dot(mu.to(v.dtype), v)

    o_ptrs = o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, acc.to(O_ptr.dtype.element_ty), mask=m_mask[:, None])


# ---------------------------------------------------------------------------
# Debug kernel: dump on-the-fly log_y so tests can verify bit-for-bit match.
# ---------------------------------------------------------------------------
@triton.jit
def _log_y_dump_kernel(
    Out_ptr,
    M,
    stride_m, stride_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Emit ln(max(i-j, 1)) exactly as ``_fwd_kernel`` does, so the
    epistemic-firewall test can verify chronology is generated inside the
    kernel (not read from a precomputed buffer) and matches the PyTorch
    reference bit-for-bit."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < M

    diff = offs_m[:, None] - offs_n[None, :]
    diff_pos = tl.maximum(diff, 1).to(tl.float32)
    log_y = tl.log(diff_pos)

    out_ptrs = Out_ptr + offs_m[:, None] * stride_m + offs_n[None, :] * stride_n
    tl.store(out_ptrs, log_y, mask=m_mask[:, None] & n_mask[None, :])


def _dump_log_y(
    M: int,
    BLOCK_M: int = 32,
    BLOCK_N: int = 32,
    device: str = "cuda",
) -> torch.Tensor:
    """Run ``_log_y_dump_kernel`` over the full (M, M) grid and return
    the result as a CUDA fp32 tensor."""
    out = torch.empty((M, M), dtype=torch.float32, device=device)
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(M, BLOCK_N))
    _log_y_dump_kernel[grid](
        out, M, out.stride(0), out.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )
    return out


# ---------------------------------------------------------------------------
# Launch helper (Phase 1: no autograd; that ships in Phase 2).
# ---------------------------------------------------------------------------
def pure_rrt_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eml_clamp: float = 20.0,
    BLOCK_M: int = 64,
    BLOCK_N: int = 64,
) -> torch.Tensor:
    """Fused Pure RRT Fidelity attention forward.

    Parameters
    ----------
    q, k, v : (B, H, M, D) CUDA tensors (fp16/bf16/fp32).
    eml_clamp : upper bound applied to the pre-exp signal (matches
        ``config.eml_x_clamp`` in the PyTorch reference; default 20.0
        keeps ``exp(s) <= ~5e8``, well inside fp32 range).
    BLOCK_M, BLOCK_N : tile sizes.  64 is a sane default on Ampere.

    Returns
    -------
    out : (B, H, M, D) tensor in the input dtype.
    """
    assert q.is_cuda and k.is_cuda and v.is_cuda, (
        "rrt_pure_kernel.pure_rrt_forward requires CUDA tensors."
    )
    assert q.shape == k.shape == v.shape, (
        f"Q/K/V shape mismatch: {q.shape} vs {k.shape} vs {v.shape}"
    )
    assert q.dim() == 4, f"Q/K/V must be (B, H, M, D); got {q.shape}"
    B, H, M, D = q.shape
    assert D in (16, 32, 64, 128, 256), (
        f"head_dim must be a supported power of 2; got {D}"
    )

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    out = torch.empty_like(q)
    sm_scale = 1.0 / math.sqrt(D)

    # fp32 inputs go through the IEEE path (slow but TF32-noise-free, so
    # the ReLU kink at eta=0 doesn't get flipped by ~5e-4 noise -- see
    # the kernel's IEEE branch comment).  fp16/bf16 always use HMMA.
    ieee = (q.dtype == torch.float32)

    grid = (triton.cdiv(M, BLOCK_M), B * H)
    _fwd_kernel[grid](
        q, k, v, out,
        sm_scale, float(eml_clamp),
        M, H,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        N_BACKBONE=N_BACKBONE,
        INV_N=INV_N_BACKBONE,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_D=D,
        IEEE=ieee,
    )
    return out


# ---------------------------------------------------------------------------
# Backward kernels (Phase 2).
#
# FlashAttention-style two-pass scheme: dQ is computed in one kernel that
# parallelises over Q-rows, then dK/dV in a second kernel that parallelises
# over K-rows.  This avoids inter-block atomics and lets each program use
# coalesced loads of its accumulator's row.
#
# We save ONLY (Q, K, V) from forward and re-derive s, eta, mu, dmu/deta
# inside each tile.  Recomputation is cheap compared to HBM round-trips
# and keeps backward memory at O(N) instead of O(N^2).
#
# Math (per edge (i, j), j <= i in bounds):
#     dmu/deta_ij = (1 + eta_ij^n)^(-(n+1)/n)
#     dL/dmu_ij   = sum_d  dO_i[d] * V_j[d]      = (dO @ V^T)_ij
#     dL/deta_ij  = dL/dmu_ij * dmu/deta_ij      * [eta_ij > 0] * [keep]
#     dL/de_ij    = dL/deta_ij                   * [eta_ij > 0]    (de/d(e-log_y) = 1)
#     dL/ds_ij    = dL/de_ij * e_ij              * [s_raw <= eml_clamp]
#     dQ_i       += sm_scale * sum_j dL/ds_ij * K_j
#     dK_j       += sm_scale * sum_i dL/ds_ij * Q_i
#     dV_j       += sum_i mu_ij * dO_i
# ---------------------------------------------------------------------------


@triton.jit
def _bwd_dQ_kernel(
    Q_ptr, K_ptr, V_ptr, dO_ptr, dQ_ptr,
    sm_scale,
    eml_clamp,
    M,
    H,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_dob, stride_doh, stride_dom, stride_dod,
    stride_dqb, stride_dqh, stride_dqm, stride_dqd,
    N_BACKBONE: tl.constexpr,
    INV_N: tl.constexpr,
    NEG_N_PLUS_1_INV_N: tl.constexpr,   # -(n+1)/n, precomputed on the host
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IEEE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    q_base = Q_ptr + pid_b * stride_qb + pid_h * stride_qh
    k_base = K_ptr + pid_b * stride_kb + pid_h * stride_kh
    v_base = V_ptr + pid_b * stride_vb + pid_h * stride_vh
    do_base = dO_ptr + pid_b * stride_dob + pid_h * stride_doh
    dq_base = dQ_ptr + pid_b * stride_dqb + pid_h * stride_dqh

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    m_mask = offs_m < M

    q = tl.load(
        q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=m_mask[:, None], other=0.0,
    )
    do = tl.load(
        do_base + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
        mask=m_mask[:, None], other=0.0,
    )

    dq = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    last_i_plus_1 = (pid_m + 1) * BLOCK_M
    n_end = ((last_i_plus_1 + BLOCK_N - 1) // BLOCK_N) * BLOCK_N

    for start_n in range(0, n_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        n_mask = offs_n < M

        k = tl.load(
            k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
            mask=n_mask[:, None], other=0.0,
        )
        v = tl.load(
            v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
            mask=n_mask[:, None], other=0.0,
        )

        # Recompute forward intermediates in-tile.  Native-dtype dots use
        # tensor cores (HMMA for fp16/bf16); accumulator is fp32.  fp32
        # inputs go through the IEEE precision path for kink-stable bit
        # comparability with torch.matmul(allow_tf32=False).
        if IEEE:
            s_raw = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale
        else:
            s_raw = tl.dot(q, tl.trans(k)) * sm_scale
        clamp_mask = s_raw <= eml_clamp
        s = tl.minimum(s_raw, eml_clamp)
        e = tl.exp(s)

        diff = offs_m[:, None] - offs_n[None, :]
        diff_pos = tl.maximum(diff, 1).to(tl.float32)
        log_y = tl.log(diff_pos)

        eta = tl.maximum(e - log_y, 0.0)
        causal = diff >= 0
        bounds = m_mask[:, None] & n_mask[None, :]
        keep = causal & bounds
        eta = tl.where(keep, eta, 0.0)
        eta_active = eta > 0.0

        eta_safe = tl.maximum(eta, 1e-30)
        log_eta = tl.log(eta_safe)
        eta_pow_n = tl.where(eta_active, tl.exp(N_BACKBONE * log_eta), 0.0)
        log_one_plus = tl.log(1.0 + eta_pow_n)
        # dmu/deta = (1 + eta^n)^(-(n+1)/n)
        dmu_deta = tl.exp(NEG_N_PLUS_1_INV_N * log_one_plus)

        # dL/dmu = dO @ V^T
        if IEEE:
            dL_dmu = tl.dot(do, tl.trans(v), input_precision="ieee")
        else:
            dL_dmu = tl.dot(do, tl.trans(v))

        dL_deta = tl.where(eta_active & keep, dL_dmu * dmu_deta, 0.0)
        dL_de = dL_deta                           # de/d(e-log_y) = 1 where eta active
        dL_ds = tl.where(clamp_mask, dL_de * e, 0.0)
        dL_ds = dL_ds * sm_scale

        # dQ_i += sum_j dL/ds_ij * K_j  (cast to k's dtype for tensor cores)
        if IEEE:
            dq += tl.dot(dL_ds.to(k.dtype), k, input_precision="ieee")
        else:
            dq += tl.dot(dL_ds.to(k.dtype), k)

    tl.store(
        dq_base + offs_m[:, None] * stride_dqm + offs_d[None, :] * stride_dqd,
        dq.to(dQ_ptr.dtype.element_ty),
        mask=m_mask[:, None],
    )


@triton.jit
def _bwd_dKdV_kernel(
    Q_ptr, K_ptr, V_ptr, dO_ptr, dK_ptr, dV_ptr,
    sm_scale,
    eml_clamp,
    M,
    H,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_dob, stride_doh, stride_dom, stride_dod,
    stride_dkb, stride_dkh, stride_dkn, stride_dkd,
    stride_dvb, stride_dvh, stride_dvn, stride_dvd,
    N_BACKBONE: tl.constexpr,
    INV_N: tl.constexpr,
    NEG_N_PLUS_1_INV_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IEEE: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    q_base = Q_ptr + pid_b * stride_qb + pid_h * stride_qh
    k_base = K_ptr + pid_b * stride_kb + pid_h * stride_kh
    v_base = V_ptr + pid_b * stride_vb + pid_h * stride_vh
    do_base = dO_ptr + pid_b * stride_dob + pid_h * stride_doh
    dk_base = dK_ptr + pid_b * stride_dkb + pid_h * stride_dkh
    dv_base = dV_ptr + pid_b * stride_dvb + pid_h * stride_dvh

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    n_mask = offs_n < M

    k = tl.load(
        k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
        mask=n_mask[:, None], other=0.0,
    )
    v = tl.load(
        v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
        mask=n_mask[:, None], other=0.0,
    )

    dk = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
    dv = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

    # Only i-tiles where some i >= j_first contribute (everything else is
    # zeroed by the causal mask anyway, but skipping saves the work).
    i_start = (pid_n * BLOCK_N // BLOCK_M) * BLOCK_M
    i_end = ((M + BLOCK_M - 1) // BLOCK_M) * BLOCK_M

    for start_m in range(i_start, i_end, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        m_mask = offs_m < M

        q = tl.load(
            q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
            mask=m_mask[:, None], other=0.0,
        )
        do = tl.load(
            do_base + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
            mask=m_mask[:, None], other=0.0,
        )

        if IEEE:
            s_raw = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale
        else:
            s_raw = tl.dot(q, tl.trans(k)) * sm_scale
        clamp_mask = s_raw <= eml_clamp
        s = tl.minimum(s_raw, eml_clamp)
        e = tl.exp(s)

        diff = offs_m[:, None] - offs_n[None, :]
        diff_pos = tl.maximum(diff, 1).to(tl.float32)
        log_y = tl.log(diff_pos)

        eta = tl.maximum(e - log_y, 0.0)
        causal = diff >= 0
        bounds = m_mask[:, None] & n_mask[None, :]
        keep = causal & bounds
        eta = tl.where(keep, eta, 0.0)
        eta_active = eta > 0.0

        eta_safe = tl.maximum(eta, 1e-30)
        log_eta = tl.log(eta_safe)
        eta_pow_n = tl.where(eta_active, tl.exp(N_BACKBONE * log_eta), 0.0)
        log_one_plus = tl.log(1.0 + eta_pow_n)
        denom_inv_n = tl.exp(INV_N * log_one_plus)
        mu = eta / denom_inv_n
        dmu_deta = tl.exp(NEG_N_PLUS_1_INV_N * log_one_plus)

        if IEEE:
            dL_dmu = tl.dot(do, tl.trans(v), input_precision="ieee")
        else:
            dL_dmu = tl.dot(do, tl.trans(v))
        dL_deta = tl.where(eta_active & keep, dL_dmu * dmu_deta, 0.0)
        dL_de = dL_deta
        dL_ds = tl.where(clamp_mask, dL_de * e, 0.0)
        dL_ds = dL_ds * sm_scale

        # dV_j += sum_i mu_ij * dO_i  =>  (BLOCK_N, BLOCK_D) += mu^T @ do
        # mu is fp32; cast to dO's dtype so tensor cores fire.
        if IEEE:
            dv += tl.dot(tl.trans(mu).to(do.dtype), do, input_precision="ieee")
            dk += tl.dot(tl.trans(dL_ds).to(q.dtype), q, input_precision="ieee")
        else:
            dv += tl.dot(tl.trans(mu).to(do.dtype), do)
            dk += tl.dot(tl.trans(dL_ds).to(q.dtype), q)

    tl.store(
        dk_base + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd,
        dk.to(dK_ptr.dtype.element_ty),
        mask=n_mask[:, None],
    )
    tl.store(
        dv_base + offs_n[:, None] * stride_dvn + offs_d[None, :] * stride_dvd,
        dv.to(dV_ptr.dtype.element_ty),
        mask=n_mask[:, None],
    )


def pure_rrt_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dO: torch.Tensor,
    eml_clamp: float = 20.0,
    BLOCK_M: int = 64,
    BLOCK_N: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the two backward kernels and return (dQ, dK, dV)."""
    assert q.is_cuda, "rrt_pure_kernel.pure_rrt_backward requires CUDA."
    assert q.shape == k.shape == v.shape == dO.shape
    B, H, M, D = q.shape
    assert D in (16, 32, 64, 128, 256), f"unsupported head_dim {D}"

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    dO = dO.contiguous()

    dQ = torch.empty_like(q)
    dK = torch.empty_like(k)
    dV = torch.empty_like(v)

    sm_scale = 1.0 / math.sqrt(D)
    neg_n_plus_1_inv_n = -(N_BACKBONE + 1.0) * INV_N_BACKBONE
    ieee = (q.dtype == torch.float32)

    grid_q = (triton.cdiv(M, BLOCK_M), B * H)
    _bwd_dQ_kernel[grid_q](
        q, k, v, dO, dQ,
        sm_scale, float(eml_clamp),
        M, H,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        dO.stride(0), dO.stride(1), dO.stride(2), dO.stride(3),
        dQ.stride(0), dQ.stride(1), dQ.stride(2), dQ.stride(3),
        N_BACKBONE=N_BACKBONE,
        INV_N=INV_N_BACKBONE,
        NEG_N_PLUS_1_INV_N=neg_n_plus_1_inv_n,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=D,
        IEEE=ieee,
    )

    grid_kv = (triton.cdiv(M, BLOCK_N), B * H)
    _bwd_dKdV_kernel[grid_kv](
        q, k, v, dO, dK, dV,
        sm_scale, float(eml_clamp),
        M, H,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        dO.stride(0), dO.stride(1), dO.stride(2), dO.stride(3),
        dK.stride(0), dK.stride(1), dK.stride(2), dK.stride(3),
        dV.stride(0), dV.stride(1), dV.stride(2), dV.stride(3),
        N_BACKBONE=N_BACKBONE,
        INV_N=INV_N_BACKBONE,
        NEG_N_PLUS_1_INV_N=neg_n_plus_1_inv_n,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=D,
        IEEE=ieee,
    )
    return dQ, dK, dV


class PureRRTKernelFn(torch.autograd.Function):
    """Autograd wrapper around the Triton fwd + bwd kernels.

    Saves only (Q, K, V) -- every intermediate (s, eta, mu) is recomputed
    inside the backward kernels to keep memory at O(N).
    """

    @staticmethod
    def forward(ctx, q, k, v, eml_clamp, BLOCK_M, BLOCK_N):
        out = pure_rrt_forward(
            q, k, v,
            eml_clamp=eml_clamp, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
        )
        ctx.save_for_backward(q, k, v)
        ctx.eml_clamp = float(eml_clamp)
        ctx.BLOCK_M = int(BLOCK_M)
        ctx.BLOCK_N = int(BLOCK_N)
        return out

    @staticmethod
    def backward(ctx, dO):
        q, k, v = ctx.saved_tensors
        dQ, dK, dV = pure_rrt_backward(
            q, k, v, dO,
            eml_clamp=ctx.eml_clamp,
            BLOCK_M=ctx.BLOCK_M,
            BLOCK_N=ctx.BLOCK_N,
        )
        # No gradients for eml_clamp, BLOCK_M, BLOCK_N (they are constants).
        return dQ, dK, dV, None, None, None


def pure_rrt_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eml_clamp: float = 20.0,
    BLOCK_M: int = 64,
    BLOCK_N: int = 64,
) -> torch.Tensor:
    """Public autograd-aware entrypoint -- this is what
    ``PureRRTAttention.forward`` will call once the CUDA dispatch lands
    in Phase 3."""
    return PureRRTKernelFn.apply(q, k, v, eml_clamp, BLOCK_M, BLOCK_N)


# ---------------------------------------------------------------------------
# Phase A: block-sparse admissibility kernels.
#
# Motivation
# ----------
# The dense kernel above visits every causal (Q-tile, K-tile) pair and lets
# the in-kernel EML ReLU drive most edges to exactly zero -- correct, but
# the FLOPs for those zeroed edges were still spent.  The Pure RRT
# experiments showed 75-97 % of all causal edges go to zero at iter 100 of
# GPT-2 Base (see runs/owt_pure_rrt_smoke_3070/run.log), so the entire
# (Q-tile, K-tile) pair is provably empty for the vast majority of tiles
# in the lower triangle.  This pre-pass computes that bitmap once per
# forward and skips the dead tiles in both fwd and bwd.
#
# Admissibility predicate
# -----------------------
# A tile (q-rows [i0, i0+BM), k-cols [j0, j0+BN)) is provably dead iff
# every edge satisfies ``eta_ij = relu(exp(s_ij) - log_y_ij) = 0``, i.e.,
# ``max_{ij in tile} s_ij <= min_{ij in tile} log_y_ij``.  Since
# ``log_y_ij = ln(max(i-j, 1))`` is monotone in (i-j), the tile-min sits
# at the lower-left corner: ``diff_min = i0 - (j0 + BN - 1)``.  When
# ``diff_min < 2`` the tile contains the diagonal cell (i == j) where
# ``log_y = 0``, and no finite ``s`` can be <= 0 after the ReLU; we always
# mark such tiles alive.  Otherwise the tile is dead iff
#
#     s_max_bound  <=  ln(ln(diff_min))
#
# Two choices for ``s_max_bound`` (selected by ``bound`` kwarg):
#   - ``'l2'``   : ``max_i ||q_i||_2 * max_j ||k_j||_2 / sqrt(d)``
#                  (Cauchy-Schwarz; tight)
#   - ``'linf'`` : ``sqrt(d) * max_i ||q_i||_inf * max_j ||k_j||_inf``
#                  (from |q.k| <= D * ||q||_inf * ||k||_inf, divided by
#                  sqrt(d); looser but trivially cheap to evaluate)
#
# We deliberately do NOT clamp the bound by ``eml_clamp`` here.  Clamping
# would let us skip a few more tiles (since s_actual <= min(bound, clamp)),
# but it complicates the kernel and the extra skips would be in the
# already-dense diagonal region where the bitmap pre-pass already costs
# more than it saves.  Conservative bound = fewer skips, never wrong.
# ---------------------------------------------------------------------------


@triton.jit
def _norms_kernel(
    X_ptr, L2_ptr, LINF_ptr,
    M, H,
    stride_xb, stride_xh, stride_xm, stride_xd,
    stride_l2b, stride_l2h, stride_l2m,
    stride_lib, stride_lih, stride_lim,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """One row-major pass per (B, H) tensor.  Writes per-row L2 and
    L-infinity norms to two (B, H, M) fp32 outputs.  Called twice from
    the launcher -- once for Q, once for K -- so the admissibility
    kernel can switch bound family at runtime without re-touching X."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    m_mask = offs_m < M

    x_base = X_ptr + pid_b * stride_xb + pid_h * stride_xh
    x_ptrs = x_base + offs_m[:, None] * stride_xm + offs_d[None, :] * stride_xd
    x = tl.load(x_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)

    # Norms get a single full-D reduction each.  Padded rows have x = 0
    # so they contribute zero to both reductions; this never inflates
    # the per-tile max in _admissibility_kernel.
    l2 = tl.sqrt(tl.sum(x * x, axis=1))
    linf = tl.max(tl.abs(x), axis=1)

    l2_base = L2_ptr + pid_b * stride_l2b + pid_h * stride_l2h
    li_base = LINF_ptr + pid_b * stride_lib + pid_h * stride_lih
    tl.store(l2_base + offs_m * stride_l2m, l2, mask=m_mask)
    tl.store(li_base + offs_m * stride_lim, linf, mask=m_mask)


@triton.jit
def _admissibility_kernel(
    QN_ptr, KN_ptr, Bitmap_ptr,
    scale,           # 1/sqrt(d) for 'l2', sqrt(d) for 'linf'
    M, H,
    stride_qn_b, stride_qn_h, stride_qn_m,
    stride_kn_b, stride_kn_h, stride_kn_m,
    stride_bm_b, stride_bm_h, stride_bm_q, stride_bm_k,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One program per (Q-tile, B*H).  Reduces max norm over its Q-tile
    once, then iterates only the causal K-tiles for that Q-row, doing
    a single max-reduce + scalar compare per pair to fill the bitmap.

    Tiles outside the causal triangle are never iterated by the sparse
    forward/backward kernels, so their bitmap entries are left at the
    initial zero (which would otherwise read as 'dead').  This is safe
    because the sparse forward's n_end loop matches the dense forward's
    own causal-rounding logic exactly.
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M

    qn_base = QN_ptr + pid_b * stride_qn_b + pid_h * stride_qn_h
    kn_base = KN_ptr + pid_b * stride_kn_b + pid_h * stride_kn_h
    bm_base = (Bitmap_ptr + pid_b * stride_bm_b + pid_h * stride_bm_h
               + pid_m * stride_bm_q)

    qn = tl.load(qn_base + offs_m * stride_qn_m, mask=m_mask, other=0.0)
    max_qn = tl.max(qn, axis=0)

    # Match the dense forward's causal-tile range exactly so we never
    # read uninitialised bitmap entries.
    last_i_plus_1 = (pid_m + 1) * BLOCK_M
    n_end_tiles = (last_i_plus_1 + BLOCK_N - 1) // BLOCK_N

    for pid_k in range(0, n_end_tiles):
        offs_n = pid_k * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < M
        kn = tl.load(kn_base + offs_n * stride_kn_m, mask=n_mask, other=0.0)
        max_kn = tl.max(kn, axis=0)
        bound = max_qn * max_kn * scale

        # diff_min = i0 - (j0 + BN - 1).  For strictly lower-tri tiles
        # we have diff_min >= 1; the diff_min == 1 case still pulls
        # log_y_min = ln(1) = 0 and we keep the tile alive (no finite
        # bound is <= 0).  For diagonal/upper-overlapping tiles
        # diff_min <= 0 and we also keep alive.
        i0 = pid_m * BLOCK_M
        j0 = pid_k * BLOCK_N
        diff_min = i0 - j0 - BLOCK_N + 1
        diff_min_f = tl.maximum(diff_min, 1).to(tl.float32)
        log_y_min = tl.log(diff_min_f)
        # Guard log(0) so dead-check is well-defined at log_y_min == 0;
        # the second branch (log_y_min > 0) is what does the actual work.
        log_log = tl.log(tl.maximum(log_y_min, 1e-30))
        alive = (log_y_min <= 0.0) | (bound > log_log)

        tl.store(bm_base + pid_k * stride_bm_k, alive.to(tl.int8))


@triton.jit
def _fwd_kernel_sparse(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    Bitmap_ptr,
    sm_scale, eml_clamp, M, H,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_bm_b, stride_bm_h, stride_bm_q, stride_bm_k,
    N_BACKBONE: tl.constexpr,
    INV_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IEEE: tl.constexpr,
):
    """Block-sparse clone of ``_fwd_kernel``.  Only structural change is
    a single byte load and Python ``if`` at the top of the K-tile loop:
    when the bitmap says the tile is dead, we skip BOTH ``tl.dot`` calls
    PLUS the EML/L^n math in between.  When the tile is alive the body
    is bit-identical to the dense kernel."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    q_base = Q_ptr + pid_b * stride_qb + pid_h * stride_qh
    k_base = K_ptr + pid_b * stride_kb + pid_h * stride_kh
    v_base = V_ptr + pid_b * stride_vb + pid_h * stride_vh
    o_base = O_ptr + pid_b * stride_ob + pid_h * stride_oh
    bm_base = (Bitmap_ptr + pid_b * stride_bm_b + pid_h * stride_bm_h
               + pid_m * stride_bm_q)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    m_mask = offs_m < M

    q_ptrs = q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)

    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    last_i_plus_1 = (pid_m + 1) * BLOCK_M
    n_end = ((last_i_plus_1 + BLOCK_N - 1) // BLOCK_N) * BLOCK_N

    for start_n in range(0, n_end, BLOCK_N):
        pid_k = start_n // BLOCK_N
        is_alive = tl.load(bm_base + pid_k * stride_bm_k)
        if is_alive != 0:
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < M

            k_ptrs = k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
            v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd

            k = tl.load(k_ptrs, mask=n_mask[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=n_mask[:, None], other=0.0)

            if IEEE:
                s = tl.dot(q, tl.trans(k), input_precision="ieee")
            else:
                s = tl.dot(q, tl.trans(k))
            s = s * sm_scale
            s = tl.minimum(s, eml_clamp)

            diff = offs_m[:, None] - offs_n[None, :]
            diff_pos = tl.maximum(diff, 1).to(tl.float32)
            log_y = tl.log(diff_pos)

            eta = tl.exp(s) - log_y
            eta = tl.maximum(eta, 0.0)
            causal = diff >= 0
            bounds = m_mask[:, None] & n_mask[None, :]
            eta = tl.where(causal & bounds, eta, 0.0)

            eta_safe = tl.maximum(eta, 1e-30)
            eta_pow_n = tl.exp(N_BACKBONE * tl.log(eta_safe))
            eta_pow_n = tl.where(eta > 0.0, eta_pow_n, 0.0)
            denom = tl.exp(INV_N * tl.log(1.0 + eta_pow_n))
            mu = eta / denom

            if IEEE:
                acc += tl.dot(mu.to(v.dtype), v, input_precision="ieee")
            else:
                acc += tl.dot(mu.to(v.dtype), v)

    o_ptrs = o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, acc.to(O_ptr.dtype.element_ty), mask=m_mask[:, None])


@triton.jit
def _bwd_dQ_kernel_sparse(
    Q_ptr, K_ptr, V_ptr, dO_ptr, dQ_ptr,
    Bitmap_ptr,
    sm_scale, eml_clamp, M, H,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_dob, stride_doh, stride_dom, stride_dod,
    stride_dqb, stride_dqh, stride_dqm, stride_dqd,
    stride_bm_b, stride_bm_h, stride_bm_q, stride_bm_k,
    N_BACKBONE: tl.constexpr,
    INV_N: tl.constexpr,
    NEG_N_PLUS_1_INV_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IEEE: tl.constexpr,
):
    """Sparse dQ: same access pattern as ``_bwd_dQ_kernel`` (Q-tile fixed,
    iterate K-tiles) so we read the bitmap row-major along
    ``stride_bm_k``.  Dead tiles contribute zero to dQ exactly the same
    way they contribute zero to the forward output, so skipping is
    arithmetically equivalent to running the dense kernel."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    q_base = Q_ptr + pid_b * stride_qb + pid_h * stride_qh
    k_base = K_ptr + pid_b * stride_kb + pid_h * stride_kh
    v_base = V_ptr + pid_b * stride_vb + pid_h * stride_vh
    do_base = dO_ptr + pid_b * stride_dob + pid_h * stride_doh
    dq_base = dQ_ptr + pid_b * stride_dqb + pid_h * stride_dqh
    bm_base = (Bitmap_ptr + pid_b * stride_bm_b + pid_h * stride_bm_h
               + pid_m * stride_bm_q)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    m_mask = offs_m < M

    q = tl.load(
        q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
        mask=m_mask[:, None], other=0.0,
    )
    do = tl.load(
        do_base + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
        mask=m_mask[:, None], other=0.0,
    )

    dq = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

    last_i_plus_1 = (pid_m + 1) * BLOCK_M
    n_end = ((last_i_plus_1 + BLOCK_N - 1) // BLOCK_N) * BLOCK_N

    for start_n in range(0, n_end, BLOCK_N):
        pid_k = start_n // BLOCK_N
        is_alive = tl.load(bm_base + pid_k * stride_bm_k)
        if is_alive != 0:
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < M

            k = tl.load(
                k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                mask=n_mask[:, None], other=0.0,
            )
            v = tl.load(
                v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                mask=n_mask[:, None], other=0.0,
            )

            if IEEE:
                s_raw = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale
            else:
                s_raw = tl.dot(q, tl.trans(k)) * sm_scale
            clamp_mask = s_raw <= eml_clamp
            s = tl.minimum(s_raw, eml_clamp)
            e = tl.exp(s)

            diff = offs_m[:, None] - offs_n[None, :]
            diff_pos = tl.maximum(diff, 1).to(tl.float32)
            log_y = tl.log(diff_pos)

            eta = tl.maximum(e - log_y, 0.0)
            causal = diff >= 0
            bounds = m_mask[:, None] & n_mask[None, :]
            keep = causal & bounds
            eta = tl.where(keep, eta, 0.0)
            eta_active = eta > 0.0

            eta_safe = tl.maximum(eta, 1e-30)
            log_eta = tl.log(eta_safe)
            eta_pow_n = tl.where(eta_active, tl.exp(N_BACKBONE * log_eta), 0.0)
            log_one_plus = tl.log(1.0 + eta_pow_n)
            dmu_deta = tl.exp(NEG_N_PLUS_1_INV_N * log_one_plus)

            if IEEE:
                dL_dmu = tl.dot(do, tl.trans(v), input_precision="ieee")
            else:
                dL_dmu = tl.dot(do, tl.trans(v))

            dL_deta = tl.where(eta_active & keep, dL_dmu * dmu_deta, 0.0)
            dL_de = dL_deta
            dL_ds = tl.where(clamp_mask, dL_de * e, 0.0)
            dL_ds = dL_ds * sm_scale

            if IEEE:
                dq += tl.dot(dL_ds.to(k.dtype), k, input_precision="ieee")
            else:
                dq += tl.dot(dL_ds.to(k.dtype), k)

    tl.store(
        dq_base + offs_m[:, None] * stride_dqm + offs_d[None, :] * stride_dqd,
        dq.to(dQ_ptr.dtype.element_ty),
        mask=m_mask[:, None],
    )


@triton.jit
def _bwd_dKdV_kernel_sparse(
    Q_ptr, K_ptr, V_ptr, dO_ptr, dK_ptr, dV_ptr,
    Bitmap_ptr,
    sm_scale, eml_clamp, M, H,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_dob, stride_doh, stride_dom, stride_dod,
    stride_dkb, stride_dkh, stride_dkn, stride_dkd,
    stride_dvb, stride_dvh, stride_dvn, stride_dvd,
    stride_bm_b, stride_bm_h, stride_bm_q, stride_bm_k,
    N_BACKBONE: tl.constexpr,
    INV_N: tl.constexpr,
    NEG_N_PLUS_1_INV_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    IEEE: tl.constexpr,
):
    """Sparse dK/dV: K-tile fixed, iterate Q-tiles (transposed pattern).
    The bitmap entry for tile pair (pid_q, pid_n) is the same byte either
    backward kernel reads -- we just walk a different axis through it
    (here we hold ``pid_n`` constant and stride along ``stride_bm_q``).
    """
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    q_base = Q_ptr + pid_b * stride_qb + pid_h * stride_qh
    k_base = K_ptr + pid_b * stride_kb + pid_h * stride_kh
    v_base = V_ptr + pid_b * stride_vb + pid_h * stride_vh
    do_base = dO_ptr + pid_b * stride_dob + pid_h * stride_doh
    dk_base = dK_ptr + pid_b * stride_dkb + pid_h * stride_dkh
    dv_base = dV_ptr + pid_b * stride_dvb + pid_h * stride_dvh
    bm_col_base = (Bitmap_ptr + pid_b * stride_bm_b + pid_h * stride_bm_h
                   + pid_n * stride_bm_k)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    n_mask = offs_n < M

    k = tl.load(
        k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd,
        mask=n_mask[:, None], other=0.0,
    )
    v = tl.load(
        v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd,
        mask=n_mask[:, None], other=0.0,
    )

    dk = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
    dv = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

    i_start = (pid_n * BLOCK_N // BLOCK_M) * BLOCK_M
    i_end = ((M + BLOCK_M - 1) // BLOCK_M) * BLOCK_M

    for start_m in range(i_start, i_end, BLOCK_M):
        pid_q = start_m // BLOCK_M
        is_alive = tl.load(bm_col_base + pid_q * stride_bm_q)
        if is_alive != 0:
            offs_m = start_m + tl.arange(0, BLOCK_M)
            m_mask = offs_m < M

            q = tl.load(
                q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd,
                mask=m_mask[:, None], other=0.0,
            )
            do = tl.load(
                do_base + offs_m[:, None] * stride_dom + offs_d[None, :] * stride_dod,
                mask=m_mask[:, None], other=0.0,
            )

            if IEEE:
                s_raw = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale
            else:
                s_raw = tl.dot(q, tl.trans(k)) * sm_scale
            clamp_mask = s_raw <= eml_clamp
            s = tl.minimum(s_raw, eml_clamp)
            e = tl.exp(s)

            diff = offs_m[:, None] - offs_n[None, :]
            diff_pos = tl.maximum(diff, 1).to(tl.float32)
            log_y = tl.log(diff_pos)

            eta = tl.maximum(e - log_y, 0.0)
            causal = diff >= 0
            bounds = m_mask[:, None] & n_mask[None, :]
            keep = causal & bounds
            eta = tl.where(keep, eta, 0.0)
            eta_active = eta > 0.0

            eta_safe = tl.maximum(eta, 1e-30)
            log_eta = tl.log(eta_safe)
            eta_pow_n = tl.where(eta_active, tl.exp(N_BACKBONE * log_eta), 0.0)
            log_one_plus = tl.log(1.0 + eta_pow_n)
            denom_inv_n = tl.exp(INV_N * log_one_plus)
            mu = eta / denom_inv_n
            dmu_deta = tl.exp(NEG_N_PLUS_1_INV_N * log_one_plus)

            if IEEE:
                dL_dmu = tl.dot(do, tl.trans(v), input_precision="ieee")
            else:
                dL_dmu = tl.dot(do, tl.trans(v))
            dL_deta = tl.where(eta_active & keep, dL_dmu * dmu_deta, 0.0)
            dL_de = dL_deta
            dL_ds = tl.where(clamp_mask, dL_de * e, 0.0)
            dL_ds = dL_ds * sm_scale

            if IEEE:
                dv += tl.dot(tl.trans(mu).to(do.dtype), do, input_precision="ieee")
                dk += tl.dot(tl.trans(dL_ds).to(q.dtype), q, input_precision="ieee")
            else:
                dv += tl.dot(tl.trans(mu).to(do.dtype), do)
                dk += tl.dot(tl.trans(dL_ds).to(q.dtype), q)

    tl.store(
        dk_base + offs_n[:, None] * stride_dkn + offs_d[None, :] * stride_dkd,
        dk.to(dK_ptr.dtype.element_ty),
        mask=n_mask[:, None],
    )
    tl.store(
        dv_base + offs_n[:, None] * stride_dvn + offs_d[None, :] * stride_dvd,
        dv.to(dV_ptr.dtype.element_ty),
        mask=n_mask[:, None],
    )


# ---------------------------------------------------------------------------
# Sparse launchers.
# ---------------------------------------------------------------------------
_VALID_BOUNDS = ('l2', 'linf')


def _compute_norms(x: torch.Tensor, BLOCK_M: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``_norms_kernel`` on a single (B, H, M, D) tensor and return
    the (L2, L_inf) per-row norms as two (B, H, M) fp32 tensors."""
    B, H, M, D = x.shape
    l2 = torch.empty((B, H, M), dtype=torch.float32, device=x.device)
    linf = torch.empty((B, H, M), dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(M, BLOCK_M), B * H)
    _norms_kernel[grid](
        x, l2, linf,
        M, H,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        l2.stride(0), l2.stride(1), l2.stride(2),
        linf.stride(0), linf.stride(1), linf.stride(2),
        BLOCK_M=BLOCK_M, BLOCK_D=D,
    )
    return l2, linf


def _build_bitmap(
    q: torch.Tensor,
    k: torch.Tensor,
    bound: str,
    BLOCK_M: int,
    BLOCK_N: int,
) -> torch.Tensor:
    """Compute norms (one pass over Q, one over K), then run the
    admissibility kernel to fill the bitmap.  The bitmap shape is
    (B, H, num_q_tiles, num_k_tiles) of int8, initialised to zero so
    any entry the admissibility kernel never writes (i.e., tiles above
    the causal triangle) is treated as 'dead' -- consistent with the
    fact that those tiles are never iterated anyway."""
    if bound not in _VALID_BOUNDS:
        raise ValueError(f"bound must be one of {_VALID_BOUNDS}; got {bound!r}")
    B, H, M, D = q.shape
    qn_l2, qn_inf = _compute_norms(q, BLOCK_M)
    kn_l2, kn_inf = _compute_norms(k, BLOCK_M)
    # The norms kernel was launched with BLOCK_M against M for both Q
    # and K (Q and K share M).  The bitmap uses BLOCK_M along the row
    # axis and BLOCK_N along the column axis.
    if bound == 'l2':
        qn_used, kn_used = qn_l2, kn_l2
        scale = 1.0 / math.sqrt(D)
    else:  # 'linf'
        qn_used, kn_used = qn_inf, kn_inf
        scale = math.sqrt(D)

    num_q_tiles = triton.cdiv(M, BLOCK_M)
    num_k_tiles = triton.cdiv(M, BLOCK_N)
    bitmap = torch.zeros(
        (B, H, num_q_tiles, num_k_tiles),
        dtype=torch.int8, device=q.device,
    )

    grid = (num_q_tiles, B * H)
    _admissibility_kernel[grid](
        qn_used, kn_used, bitmap,
        float(scale),
        M, H,
        qn_used.stride(0), qn_used.stride(1), qn_used.stride(2),
        kn_used.stride(0), kn_used.stride(1), kn_used.stride(2),
        bitmap.stride(0), bitmap.stride(1), bitmap.stride(2), bitmap.stride(3),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )
    return bitmap


def pure_rrt_forward_sparse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eml_clamp: float = 20.0,
    BLOCK_M: int = 64,
    BLOCK_N: int = 64,
    bound: str = 'l2',
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-sparse forward: norms -> admissibility -> sparse fwd.

    Returns ``(out, bitmap)``.  The bitmap is returned so the autograd
    wrapper can save it and reuse it in backward without re-running the
    pre-pass (saves the L2/L_inf reductions over Q and K, plus the
    per-tile comparison)."""
    assert q.is_cuda and k.is_cuda and v.is_cuda
    assert q.shape == k.shape == v.shape
    assert q.dim() == 4, f"Q/K/V must be (B, H, M, D); got {q.shape}"
    B, H, M, D = q.shape
    assert D in (16, 32, 64, 128, 256), f"head_dim must be a supported power of 2; got {D}"

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    bitmap = _build_bitmap(q, k, bound=bound, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)

    out = torch.empty_like(q)
    sm_scale = 1.0 / math.sqrt(D)
    ieee = (q.dtype == torch.float32)

    grid = (triton.cdiv(M, BLOCK_M), B * H)
    _fwd_kernel_sparse[grid](
        q, k, v, out,
        bitmap,
        sm_scale, float(eml_clamp),
        M, H,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        bitmap.stride(0), bitmap.stride(1), bitmap.stride(2), bitmap.stride(3),
        N_BACKBONE=N_BACKBONE,
        INV_N=INV_N_BACKBONE,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=D,
        IEEE=ieee,
    )
    return out, bitmap


def pure_rrt_backward_sparse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dO: torch.Tensor,
    bitmap: torch.Tensor,
    eml_clamp: float = 20.0,
    BLOCK_M: int = 64,
    BLOCK_N: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sparse backward: reuses the forward's bitmap for both dQ and dKdV.
    """
    assert q.is_cuda
    assert q.shape == k.shape == v.shape == dO.shape
    B, H, M, D = q.shape

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    dO = dO.contiguous()
    bitmap = bitmap.contiguous()

    dQ = torch.empty_like(q)
    dK = torch.empty_like(k)
    dV = torch.empty_like(v)

    sm_scale = 1.0 / math.sqrt(D)
    neg_n_plus_1_inv_n = -(N_BACKBONE + 1.0) * INV_N_BACKBONE
    ieee = (q.dtype == torch.float32)

    grid_q = (triton.cdiv(M, BLOCK_M), B * H)
    _bwd_dQ_kernel_sparse[grid_q](
        q, k, v, dO, dQ,
        bitmap,
        sm_scale, float(eml_clamp),
        M, H,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        dO.stride(0), dO.stride(1), dO.stride(2), dO.stride(3),
        dQ.stride(0), dQ.stride(1), dQ.stride(2), dQ.stride(3),
        bitmap.stride(0), bitmap.stride(1), bitmap.stride(2), bitmap.stride(3),
        N_BACKBONE=N_BACKBONE,
        INV_N=INV_N_BACKBONE,
        NEG_N_PLUS_1_INV_N=neg_n_plus_1_inv_n,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=D,
        IEEE=ieee,
    )

    grid_kv = (triton.cdiv(M, BLOCK_N), B * H)
    _bwd_dKdV_kernel_sparse[grid_kv](
        q, k, v, dO, dK, dV,
        bitmap,
        sm_scale, float(eml_clamp),
        M, H,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        dO.stride(0), dO.stride(1), dO.stride(2), dO.stride(3),
        dK.stride(0), dK.stride(1), dK.stride(2), dK.stride(3),
        dV.stride(0), dV.stride(1), dV.stride(2), dV.stride(3),
        bitmap.stride(0), bitmap.stride(1), bitmap.stride(2), bitmap.stride(3),
        N_BACKBONE=N_BACKBONE,
        INV_N=INV_N_BACKBONE,
        NEG_N_PLUS_1_INV_N=neg_n_plus_1_inv_n,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_D=D,
        IEEE=ieee,
    )
    return dQ, dK, dV


class PureRRTKernelSparseFn(torch.autograd.Function):
    """Autograd wrapper for the sparse fwd + bwd kernels.

    Saves (Q, K, V, bitmap) so backward can reuse the same bitmap the
    forward built.  Skipping the bitmap rebuild in backward costs a
    handful of bytes per batch (bitmap is num_q_tiles * num_k_tiles
    bytes per (B, H) -- O(N^2 / BM*BN), trivial) but saves another
    norms-kernel pass over Q and K plus the admissibility reductions.
    """

    @staticmethod
    def forward(ctx, q, k, v, eml_clamp, BLOCK_M, BLOCK_N, bound):
        out, bitmap = pure_rrt_forward_sparse(
            q, k, v,
            eml_clamp=eml_clamp,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            bound=bound,
        )
        ctx.save_for_backward(q, k, v, bitmap)
        ctx.eml_clamp = float(eml_clamp)
        ctx.BLOCK_M = int(BLOCK_M)
        ctx.BLOCK_N = int(BLOCK_N)
        return out

    @staticmethod
    def backward(ctx, dO):
        q, k, v, bitmap = ctx.saved_tensors
        dQ, dK, dV = pure_rrt_backward_sparse(
            q, k, v, dO, bitmap,
            eml_clamp=ctx.eml_clamp,
            BLOCK_M=ctx.BLOCK_M,
            BLOCK_N=ctx.BLOCK_N,
        )
        return dQ, dK, dV, None, None, None, None


def pure_rrt_attention_sparse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eml_clamp: float = 20.0,
    BLOCK_M: int = 64,
    BLOCK_N: int = 64,
    bound: str = 'l2',
) -> torch.Tensor:
    """Public autograd-aware entrypoint for the block-sparse kernel.
    Mirrors ``pure_rrt_attention`` (the dense path) plus the ``bound``
    knob.  Output is bit-comparable to the dense path within the
    same numerical floor (skipped tiles contribute exactly zero, which
    is exactly what the in-kernel EML ReLU would have produced)."""
    return PureRRTKernelSparseFn.apply(q, k, v, eml_clamp, BLOCK_M, BLOCK_N, bound)


def estimate_block_skip_ratio(bitmap: torch.Tensor, T: int, BLOCK_M: int, BLOCK_N: int) -> dict:
    """Cheap host-side telemetry: given a returned bitmap and the
    sequence length, compute the fraction of (in-range) tiles the
    kernel skipped.  Used by the bench script."""
    B, H, NQT, NKT = bitmap.shape
    # In-range == lower-triangular causal tile mask the admissibility
    # kernel actually wrote into.  Build it once on host then count.
    q_tiles = torch.arange(NQT, device=bitmap.device).view(NQT, 1)
    k_tiles = torch.arange(NKT, device=bitmap.device).view(1, NKT)
    # K-tile pid_k is iterated by the forward iff
    # pid_k * BLOCK_N < (pid_m + 1) * BLOCK_M, i.e., pid_k <= floor(((pid_m+1)*BM - 1)/BN).
    causal_tile_mask = (k_tiles * BLOCK_N) < ((q_tiles + 1) * BLOCK_M)
    in_range = causal_tile_mask.expand(B, H, NQT, NKT)
    total_in_range = int(in_range.sum().item())
    alive_in_range = int(((bitmap != 0) & in_range).sum().item())
    skipped = total_in_range - alive_in_range
    skip_ratio = skipped / total_in_range if total_in_range > 0 else 0.0
    return {
        'total_tiles': total_in_range,
        'alive_tiles': alive_in_range,
        'skipped_tiles': skipped,
        'skip_ratio': skip_ratio,
    }


# ---------------------------------------------------------------------------
# Pure-PyTorch reference, used by the tests.  Mirrors the math in
# rrt_pure_attention.py minus the QKV projection / output projection /
# dropout, so the kernel can be unit-tested against raw tensors.
# ---------------------------------------------------------------------------
def pure_rrt_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eml_clamp: float = 20.0,
    n: float = N_BACKBONE,
) -> torch.Tensor:
    B, H, M, D = q.shape
    sm_scale = 1.0 / math.sqrt(D)
    s = (q.float() @ k.float().transpose(-2, -1)) * sm_scale
    if eml_clamp is not None:
        s = s.clamp(max=eml_clamp)
    i_idx = torch.arange(M, device=q.device).view(M, 1)
    j_idx = torch.arange(M, device=q.device).view(1, M)
    diff = i_idx - j_idx
    diff_pos = torch.clamp(diff, min=1).float()
    log_y = torch.log(diff_pos).view(1, 1, M, M)
    eta = torch.relu(torch.exp(s) - log_y)
    causal = (diff >= 0).view(1, 1, M, M)
    eta = torch.where(causal, eta, torch.zeros_like(eta))
    mu = eta / (1.0 + eta.pow(n)).pow(1.0 / n)
    out = mu @ v.float()
    return out.to(q.dtype)


# ---------------------------------------------------------------------------
# Pure-PyTorch hand-coded backward (no autograd) -- the analytical formula
# the Triton kernels implement, written in PyTorch so torch.autograd.gradcheck
# can exercise it at fp64 (Triton's tl.dot does not support fp64).  If this
# gradchecks, the analytical formula is correct; if the Triton-kernel grads
# match this one in fp32, the kernel implements the formula correctly.
# ---------------------------------------------------------------------------
class PureRRTReferenceFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, eml_clamp, n):
        B, H, M, D = q.shape
        sm_scale = 1.0 / math.sqrt(D)
        s_raw = (q @ k.transpose(-2, -1)) * sm_scale
        clamp_mask = s_raw <= eml_clamp
        s = s_raw.clamp(max=eml_clamp)
        e = torch.exp(s)
        i_idx = torch.arange(M, device=q.device).view(M, 1)
        j_idx = torch.arange(M, device=q.device).view(1, M)
        diff = i_idx - j_idx
        causal = (diff >= 0).view(1, 1, M, M)
        log_y = torch.log(torch.clamp(diff, min=1).to(q.dtype)).view(1, 1, M, M)
        eta = torch.clamp(e - log_y, min=0.0)
        eta = torch.where(causal, eta, torch.zeros_like(eta))
        eta_pow_n = torch.where(
            eta > 0,
            eta.pow(n),
            torch.zeros_like(eta),
        )
        one_plus = 1.0 + eta_pow_n
        denom = one_plus.pow(1.0 / n)
        mu = eta / denom
        out = mu @ v
        ctx.save_for_backward(q, k, v, e, eta, eta_pow_n, one_plus, mu, clamp_mask, causal)
        ctx.eml_clamp = float(eml_clamp)
        ctx.n = float(n)
        ctx.sm_scale = sm_scale
        return out

    @staticmethod
    def backward(ctx, dO):
        q, k, v, e, eta, eta_pow_n, one_plus, mu, clamp_mask, causal = ctx.saved_tensors
        n = ctx.n
        sm_scale = ctx.sm_scale

        # dmu/deta = (1 + eta^n)^(-(n+1)/n)
        dmu_deta = one_plus.pow(-(n + 1.0) / n)

        eta_active = eta > 0
        keep = causal & eta_active

        # dL/dmu = dO @ V^T
        dL_dmu = dO @ v.transpose(-2, -1)

        dL_deta = torch.where(keep, dL_dmu * dmu_deta, torch.zeros_like(dL_dmu))
        dL_de = dL_deta
        dL_ds = torch.where(clamp_mask, dL_de * e, torch.zeros_like(dL_de))
        dL_ds = dL_ds * sm_scale

        dQ = dL_ds @ k
        dK = dL_ds.transpose(-2, -1) @ q
        dV = mu.transpose(-2, -1) @ dO

        return dQ, dK, dV, None, None


def pure_rrt_reference_autograd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eml_clamp: float = 20.0,
    n: float = N_BACKBONE,
) -> torch.Tensor:
    """Reference forward + analytical backward in pure PyTorch.

    Used by Phase 2 tests to:
      * gradcheck the analytical backward formula at fp64
      * provide a ground-truth comparison for the Triton kernel grads
    """
    return PureRRTReferenceFn.apply(q, k, v, eml_clamp, n)
