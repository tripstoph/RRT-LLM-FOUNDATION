"""Triton kernel for Pure RRT Fidelity Attention -- v2 (INT8 + strict error).

This module is a sibling of ``rrt_pure_kernel.py``.  The dense forward /
backward kernels and the L^2 / L_inf sparse pipeline live there and stay
byte-identical.  This file adds the INT8 + strict-error coarse
admissibility pre-pass (see ``docs/RRT_architecture-specs.md`` § 5α).

Why a v2 file:

    * v1's admissibility pre-pass collapses Q and K to per-row L^2
      norms before the Cauchy-Schwarz upper bound.  At d_head=64 in
      production weights the L^2 bound mean-skips only 0.0345 % of
      tiles on the 355M checkpoint -- 1 200x off the oracle ceiling.
    * v2's admissibility pre-pass instead does a real, exact INT8 dot
      product per 256x256 coarse tile pair, scales it back, and adds a
      strict worst-case quantization-error correction term:

            bound = (max_int * s_q * s_k + D * 127 * s_q * s_k) / sqrt(D)

      where ``s_q = max(|Q_coarse|) / 127`` and ``s_k`` analogously.
      This bound is a strict upper bound on the true tile max(s_ij);
      tiles it marks dead are mathematically guaranteed to contribute
      exactly zero to the dense forward output.  Empirical mean-skip
      on the 355M ckpt: 41.51 % (1 200x the L^2 baseline).

Kernel layout:

    _absmax_coarse_kernel
      Per (B*H, coarse-Q-tile) program.  Loads 4 sub-tiles of 64 rows
      each, accumulates the scalar max(abs) of (256, D) into one fp32.
      Output: (B, H, Tc) fp32 where Tc = M // BLOCK_COARSE.

    _admissibility_int8_coarse_kernel
      Per (B*H, coarse-Q-tile) program.  Walks every causal coarse
      K-tile.  For each pair, does 16 (4x4) sub-matmuls of shape
      (BLOCK_SUB, D) @ (BLOCK_SUB, D).T using INT8 inputs and an INT32
      accumulator (one sm86 ``mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32``
      tile per sub-matmul on Ampere; same instruction on Hopper at 2x
      the BF16 throughput).  Aggregates per-pair max, applies the
      strict error correction, thresholds against ln(ln(diff_min)),
      writes one int8 bit to the coarse bitmap.

    _fwd_kernel_sparse_v2, _bwd_dQ_kernel_sparse_v2, _bwd_dKdV_kernel_sparse_v2
      Surgical copies of v1's sparse fwd/bwd kernels.  The ONLY change
      is the bitmap-index calculation: instead of indexing per-fine-
      tile via ``pid_k * stride_bm_k``, we index per-coarse-tile via
      ``(pid_m // STEP_Q) * stride_bm_qc + (pid_k // STEP_K) * stride_bm_kc``.
      Sub-tile math inside an alive coarse region is bit-identical to
      v1; we just skip 16 fine tiles at once when the coarse tile is
      dead.

Constraints:

    * ``BLOCK_COARSE`` must be a multiple of ``BLOCK_SUB`` and of the
      fine-grid ``BLOCK_M / BLOCK_N``.  Defaults are 256 / 64 / 64.
    * ``M`` (sequence length) must be a multiple of ``BLOCK_COARSE``.
      For the 355M production checkpoint ``M=2048`` and the giant-
      context demo ``M=16384`` this is always 8 or 64 coarse tiles --
      both clean.  If non-aligned shapes are ever needed, pad before
      the kernel and slice after.
    * ``head_dim D`` must be in {16, 32, 64, 128, 256} (same as v1)
      AND must be a multiple of 16 (the INT8 tensor-core tile size).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl

# Reuse v1's epistemic-firewall-loaded constants.  Importing here means
# v1's load-substrate-constants happens once at module-import time and
# the same N_BACKBONE float is baked into both v1 and v2 launches; no
# risk of v2 diverging from v1's L^n exponent.
from rrt_pure_kernel import N_BACKBONE, INV_N_BACKBONE


# ---------------------------------------------------------------------------
# Tile geometry.
# ---------------------------------------------------------------------------
# Coarse-tile size that the bitmap is built at.  16x speedup over a 64x64
# bitmap because each coarse-dead bit lets the forward kernel skip 16
# fine tiles at once.  256 is the largest size that lets us fit four
# (64, 64) int32 accumulator tiles in registers per sub-matmul (one
# (256, 256) int32 tile would be 256 KB -- way over the 96-128 KB
# register file).
BLOCK_COARSE_DEFAULT: int = 256

# Sub-matmul size for the INT8 GEMM inside the admissibility kernel.
# (64, 64) int32 accumulator = 16 KB; safely fits in registers.
BLOCK_SUB_DEFAULT: int = 64

# Quantization range (symmetric int8: [-INT8_RANGE, +INT8_RANGE]).
INT8_RANGE: int = 127


# ---------------------------------------------------------------------------
# 1. Coarse absmax: per-coarse-tile scaling factor for symmetric int8.
# ---------------------------------------------------------------------------
@triton.jit
def _absmax_coarse_kernel(
    X_ptr, S_ptr,
    M, H,
    stride_xb, stride_xh, stride_xm, stride_xd,
    stride_sb, stride_sh, stride_sc,
    BLOCK_COARSE: tl.constexpr,
    BLOCK_SUB: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """One program per (B*H, coarse-tile) computes max(|X|) over a
    (BLOCK_COARSE, D) slab of X and writes a single fp32 scalar to S.

    We load the slab in BLOCK_COARSE // BLOCK_SUB chunks of (BLOCK_SUB, D)
    because a full (256, 64) fp32 tile would be 64 KB in registers -- too
    big.  Per chunk we take ``tl.max(tl.abs(x))`` (collapses both axes),
    accumulate a running scalar, store at the end.

    Padded rows beyond M are loaded as zero via ``mask=...`` so they
    never inflate the absmax.
    """
    pid_c = tl.program_id(0)      # coarse-tile index
    pid_bh = tl.program_id(1)     # batch * head
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    NUM_SUB: tl.constexpr = BLOCK_COARSE // BLOCK_SUB

    x_base = X_ptr + pid_b * stride_xb + pid_h * stride_xh
    offs_d = tl.arange(0, BLOCK_D)

    s_acc = 0.0  # promoted to tl scalar on first tl.maximum below
    for sub in tl.static_range(0, NUM_SUB):
        offs_m = (pid_c * BLOCK_COARSE
                  + sub * BLOCK_SUB
                  + tl.arange(0, BLOCK_SUB))
        m_mask = offs_m < M
        ptrs = x_base + offs_m[:, None] * stride_xm + offs_d[None, :] * stride_xd
        x = tl.load(ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
        sub_max = tl.max(tl.abs(x))
        s_acc = tl.maximum(s_acc, sub_max)

    s_ptr = S_ptr + pid_b * stride_sb + pid_h * stride_sh + pid_c * stride_sc
    tl.store(s_ptr, s_acc)


# ---------------------------------------------------------------------------
# 2. INT8 + strict-error coarse admissibility.
# ---------------------------------------------------------------------------
@triton.jit
def _admissibility_int8_coarse_kernel(
    Q_ptr, K_ptr,
    SQ_ptr, SK_ptr,
    Bitmap_ptr,
    M, H, D_f,                  # D_f is the python float head_dim (for the bound formula)
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_sqb, stride_sqh, stride_sqc,
    stride_skb, stride_skh, stride_skc,
    stride_bm_b, stride_bm_h, stride_bm_qc, stride_bm_kc,
    BLOCK_COARSE: tl.constexpr,
    BLOCK_SUB: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """One program per (B*H, coarse-Q-tile).  Walks every causal coarse
    K-tile for that row, builds the INT8 + strict-error upper bound on
    max(s_ij), compares against the per-tile ln(ln(diff_min)) threshold,
    writes one int8 bit to the coarse bitmap.

    Math (MATH_HOLDER_BOUND.md Sec. 5):

        s_q = max(|Q_coarse|) / 127                 # per coarse-Q-tile
        s_k = max(|K_coarse|) / 127                 # per coarse-K-tile
        Q_int = round(Q / s_q).clamp(-127, 127)
        K_int = round(K / s_k).clamp(-127, 127)

        max_int   = max over (i,j) in tile-pair of (Q_int_i . K_int_j)
        bound_raw = max_int * s_q * s_k             # scale back
        error     = d_head * 127 * s_q * s_k        # strict worst case
        bound     = (bound_raw + error) / sqrt(d_head)

        alive = (log_y_min <= 0) | (bound > ln(ln(diff_min)))

    Inside one coarse tile pair, we partition the (BLOCK_COARSE,
    BLOCK_COARSE) max into NUM_SUB x NUM_SUB sub-matmul maxes:

        max(A) where A = Q_full . K_full.T
              == max over (qs, ks) of max(Q[qs*BS:(qs+1)*BS] . K[ks*BS:(ks+1)*BS].T)

    so we never have to materialise the full (256, 256) int32 tile.
    """
    pid_qc = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    NUM_SUB: tl.constexpr = BLOCK_COARSE // BLOCK_SUB
    offs_d = tl.arange(0, BLOCK_D)

    q_base = Q_ptr + pid_b * stride_qb + pid_h * stride_qh
    k_base = K_ptr + pid_b * stride_kb + pid_h * stride_kh
    sq_base = SQ_ptr + pid_b * stride_sqb + pid_h * stride_sqh
    sk_base = SK_ptr + pid_b * stride_skb + pid_h * stride_skh
    bm_base = (Bitmap_ptr + pid_b * stride_bm_b + pid_h * stride_bm_h
               + pid_qc * stride_bm_qc)

    s_q = tl.load(sq_base + pid_qc * stride_sqc)
    s_q_safe = tl.maximum(s_q, 1e-10)            # guard divide-by-zero on all-zero tiles
    inv_sq = 1.0 / s_q_safe
    sqrt_d = tl.sqrt(D_f)

    # Match v1's causal-tile loop range: we visit every coarse K-tile
    # whose first column is causally <= the last row of our Q-tile.
    last_i_plus_1 = (pid_qc + 1) * BLOCK_COARSE
    n_end_kc = (last_i_plus_1 + BLOCK_COARSE - 1) // BLOCK_COARSE

    for pid_kc in range(0, n_end_kc):
        s_k = tl.load(sk_base + pid_kc * stride_skc)
        s_k_safe = tl.maximum(s_k, 1e-10)
        inv_sk = 1.0 / s_k_safe

        # Per coarse-pair: aggregate max over NUM_SUB x NUM_SUB INT8
        # sub-matmuls.  Python int literal -- promoted to tl int32
        # scalar on first tl.maximum below.  Using INT32_MIN as the
        # identity.
        pair_max_i32 = -2147483648

        # Runtime range (not tl.static_range): full compile-time
        # unrolling of 4x4 sub-tiles balloons shmem past the 100 KB
        # SM86 limit because Triton's pipeliner allocates a separate
        # shmem stage per unrolled tl.load.  A runtime loop reuses the
        # same shmem buffer across iterations.
        for q_sub in range(0, NUM_SUB):
            offs_m_sub = (pid_qc * BLOCK_COARSE
                          + q_sub * BLOCK_SUB
                          + tl.arange(0, BLOCK_SUB))
            m_mask = offs_m_sub < M
            q_chunk = tl.load(
                q_base + offs_m_sub[:, None] * stride_qm + offs_d[None, :] * stride_qd,
                mask=m_mask[:, None], other=0.0,
            ).to(tl.float32)
            # Symmetric round-to-nearest, half away from zero.
            q_scaled = q_chunk * inv_sq
            q_rounded = tl.where(
                q_scaled >= 0.0, q_scaled + 0.5, q_scaled - 0.5,
            ).to(tl.int32)
            # 127 == INT8_RANGE (kept as a literal because Triton @jit
            # cannot resolve non-constexpr module-level globals).
            q_clamped = tl.minimum(tl.maximum(q_rounded, -127), 127)
            q_int = q_clamped.to(tl.int8)

            for k_sub in range(0, NUM_SUB):
                offs_n_sub = (pid_kc * BLOCK_COARSE
                              + k_sub * BLOCK_SUB
                              + tl.arange(0, BLOCK_SUB))
                n_mask = offs_n_sub < M
                k_chunk = tl.load(
                    k_base + offs_n_sub[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                    mask=n_mask[:, None], other=0.0,
                ).to(tl.float32)
                k_scaled = k_chunk * inv_sk
                k_rounded = tl.where(
                    k_scaled >= 0.0, k_scaled + 0.5, k_scaled - 0.5,
                ).to(tl.int32)
                k_clamped = tl.minimum(tl.maximum(k_rounded, -127), 127)
                k_int = k_clamped.to(tl.int8)

                # INT8 GEMM with INT32 accumulator.  Output shape:
                # (BLOCK_SUB, BLOCK_SUB) int32.
                acc = tl.dot(q_int, tl.trans(k_int), out_dtype=tl.int32)

                # Padded rows on the LAST sub of the last coarse tile
                # would have had x=0 -> q_int=0 -> rows of zeros in acc.
                # Those rows contribute 0 to the max which is safe (the
                # real-data rows have at least one positive entry once
                # absmax > 0; if absmax == 0 the whole tile is dead by
                # construction).
                sub_max = tl.max(acc)
                pair_max_i32 = tl.maximum(pair_max_i32, sub_max)

        # Scale back to fp32 and add the strict error correction.
        # MATH_HOLDER_BOUND.md Sec. 5 derivation:
        #   error_per_element <= 127 * s_q * s_k  (linear cross-terms
        #   dominate the second-order eq*ek term).
        #   summed over d_head:  d * 127 * s_q * s_k.
        bound_raw = pair_max_i32.to(tl.float32) * s_q * s_k
        # error = d_head * 127 * s_q * s_k  (127 == INT8_RANGE inlined
        # because Triton kernels cannot read non-constexpr globals).
        error = D_f * 127.0 * s_q * s_k
        bound = (bound_raw + error) / sqrt_d

        # Threshold against ln(ln(diff_min_coarse)) exactly like v1's
        # _admissibility_kernel (rrt_pure_kernel.py lines 858-866).
        i0 = pid_qc * BLOCK_COARSE
        j0 = pid_kc * BLOCK_COARSE
        diff_min = i0 - j0 - BLOCK_COARSE + 1
        diff_min_f = tl.maximum(diff_min, 1).to(tl.float32)
        log_y_min = tl.log(diff_min_f)
        log_log = tl.log(tl.maximum(log_y_min, 1e-30))
        alive = (log_y_min <= 0.0) | (bound > log_log)

        tl.store(bm_base + pid_kc * stride_bm_kc, alive.to(tl.int8))


# ---------------------------------------------------------------------------
# 3. Sparse forward / backward kernels with COARSE bitmap indexing.
# ---------------------------------------------------------------------------
@triton.jit
def _fwd_kernel_sparse_v2(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    Bitmap_ptr,
    sm_scale, eml_clamp, M, H,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_bm_b, stride_bm_h, stride_bm_qc, stride_bm_kc,
    N_BACKBONE: tl.constexpr,
    INV_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_COARSE: tl.constexpr,
    IEEE: tl.constexpr,
):
    """Coarse-bitmap clone of ``_fwd_kernel_sparse``.  Every fine
    K-tile maps to one coarse K-tile via integer division.  When the
    coarse bit is dead, we skip the fine tile's TWO ``tl.dot`` calls
    PLUS the EML/L^n math in between -- bit-identical to v1's
    per-fine-tile skip, just with 16x fewer bits to read.

    Math inside an alive coarse tile is bit-for-bit identical to v1.
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    STEP_Q: tl.constexpr = BLOCK_COARSE // BLOCK_M
    STEP_K: tl.constexpr = BLOCK_COARSE // BLOCK_N

    q_base = Q_ptr + pid_b * stride_qb + pid_h * stride_qh
    k_base = K_ptr + pid_b * stride_kb + pid_h * stride_kh
    v_base = V_ptr + pid_b * stride_vb + pid_h * stride_vh
    o_base = O_ptr + pid_b * stride_ob + pid_h * stride_oh
    pid_qc = pid_m // STEP_Q
    bm_base = (Bitmap_ptr + pid_b * stride_bm_b + pid_h * stride_bm_h
               + pid_qc * stride_bm_qc)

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
        pid_kc = pid_k // STEP_K
        is_alive = tl.load(bm_base + pid_kc * stride_bm_kc)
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
def _bwd_dQ_kernel_sparse_v2(
    Q_ptr, K_ptr, V_ptr, dO_ptr, dQ_ptr,
    Bitmap_ptr,
    sm_scale, eml_clamp, M, H,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_dob, stride_doh, stride_dom, stride_dod,
    stride_dqb, stride_dqh, stride_dqm, stride_dqd,
    stride_bm_b, stride_bm_h, stride_bm_qc, stride_bm_kc,
    N_BACKBONE: tl.constexpr,
    INV_N: tl.constexpr,
    NEG_N_PLUS_1_INV_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_COARSE: tl.constexpr,
    IEEE: tl.constexpr,
):
    """Coarse-bitmap clone of ``_bwd_dQ_kernel_sparse``."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    STEP_Q: tl.constexpr = BLOCK_COARSE // BLOCK_M
    STEP_K: tl.constexpr = BLOCK_COARSE // BLOCK_N

    q_base = Q_ptr + pid_b * stride_qb + pid_h * stride_qh
    k_base = K_ptr + pid_b * stride_kb + pid_h * stride_kh
    v_base = V_ptr + pid_b * stride_vb + pid_h * stride_vh
    do_base = dO_ptr + pid_b * stride_dob + pid_h * stride_doh
    dq_base = dQ_ptr + pid_b * stride_dqb + pid_h * stride_dqh
    pid_qc = pid_m // STEP_Q
    bm_base = (Bitmap_ptr + pid_b * stride_bm_b + pid_h * stride_bm_h
               + pid_qc * stride_bm_qc)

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
        pid_kc = pid_k // STEP_K
        is_alive = tl.load(bm_base + pid_kc * stride_bm_kc)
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
def _bwd_dKdV_kernel_sparse_v2(
    Q_ptr, K_ptr, V_ptr, dO_ptr, dK_ptr, dV_ptr,
    Bitmap_ptr,
    sm_scale, eml_clamp, M, H,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_dob, stride_doh, stride_dom, stride_dod,
    stride_dkb, stride_dkh, stride_dkn, stride_dkd,
    stride_dvb, stride_dvh, stride_dvn, stride_dvd,
    stride_bm_b, stride_bm_h, stride_bm_qc, stride_bm_kc,
    N_BACKBONE: tl.constexpr,
    INV_N: tl.constexpr,
    NEG_N_PLUS_1_INV_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_COARSE: tl.constexpr,
    IEEE: tl.constexpr,
):
    """Coarse-bitmap clone of ``_bwd_dKdV_kernel_sparse``.  K-tile is
    fixed, iterate Q-tiles; bitmap is read with ``pid_kc`` constant and
    ``pid_qc`` varying along ``stride_bm_qc``."""
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    STEP_Q: tl.constexpr = BLOCK_COARSE // BLOCK_M
    STEP_K: tl.constexpr = BLOCK_COARSE // BLOCK_N

    q_base = Q_ptr + pid_b * stride_qb + pid_h * stride_qh
    k_base = K_ptr + pid_b * stride_kb + pid_h * stride_kh
    v_base = V_ptr + pid_b * stride_vb + pid_h * stride_vh
    do_base = dO_ptr + pid_b * stride_dob + pid_h * stride_doh
    dk_base = dK_ptr + pid_b * stride_dkb + pid_h * stride_dkh
    dv_base = dV_ptr + pid_b * stride_dvb + pid_h * stride_dvh
    pid_kc = pid_n // STEP_K
    bm_col_base = (Bitmap_ptr + pid_b * stride_bm_b + pid_h * stride_bm_h
                   + pid_kc * stride_bm_kc)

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
        pid_qc = pid_q // STEP_Q
        is_alive = tl.load(bm_col_base + pid_qc * stride_bm_qc)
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
# Python wrappers and launchers.
# ---------------------------------------------------------------------------
def _compute_absmax_coarse(
    x: torch.Tensor,
    BLOCK_COARSE: int,
    BLOCK_SUB: int,
) -> torch.Tensor:
    """Run ``_absmax_coarse_kernel`` over a (B, H, M, D) tensor.

    Returns
    -------
    s : (B, H, Tc) fp32 tensor where Tc = ceil(M / BLOCK_COARSE).
        ``s[b, h, c] == max(abs(x[b, h, c*BLOCK_COARSE:(c+1)*BLOCK_COARSE, :]))``.

    The padded rows (when M is not a multiple of BLOCK_COARSE) load as
    zero so they never inflate the max.
    """
    B, H, M, D = x.shape
    assert BLOCK_COARSE % BLOCK_SUB == 0, (
        f"BLOCK_COARSE ({BLOCK_COARSE}) must be a multiple of BLOCK_SUB ({BLOCK_SUB})"
    )
    Tc = triton.cdiv(M, BLOCK_COARSE)
    s = torch.empty((B, H, Tc), dtype=torch.float32, device=x.device)
    grid = (Tc, B * H)
    _absmax_coarse_kernel[grid](
        x, s,
        M, H,
        x.stride(0), x.stride(1), x.stride(2), x.stride(3),
        s.stride(0), s.stride(1), s.stride(2),
        BLOCK_COARSE=BLOCK_COARSE, BLOCK_SUB=BLOCK_SUB, BLOCK_D=D,
    )
    return s


def _build_bitmap_v2(
    q: torch.Tensor,
    k: torch.Tensor,
    BLOCK_COARSE: int = BLOCK_COARSE_DEFAULT,
    BLOCK_SUB: int = BLOCK_SUB_DEFAULT,
) -> torch.Tensor:
    """Compute the coarse-grid alive bitmap for INT8 + strict-error
    admissibility.

    Returns
    -------
    bitmap_coarse : (B, H, Tc, Tc) int8 tensor.  ``Tc = M // BLOCK_COARSE``.
        ``bitmap_coarse[b, h, qc, kc] == 1`` iff the (qc, kc) coarse
        tile pair is alive under the strict-error INT8 bound; ``0``
        otherwise.  Entries above the causal triangle stay at the
        initial-zero (matching v1's convention: those tiles are never
        iterated by the sparse fwd/bwd kernels anyway).
    """
    assert q.is_cuda and k.is_cuda
    assert q.shape == k.shape
    B, H, M, D = q.shape
    assert M % BLOCK_COARSE == 0, (
        f"M ({M}) must be a multiple of BLOCK_COARSE ({BLOCK_COARSE}). "
        f"Pad your sequence to the next multiple before calling the v2 kernel."
    )
    assert D in (16, 32, 64, 128, 256), (
        f"head_dim must be in {{16, 32, 64, 128, 256}}; got {D}"
    )
    assert D % 16 == 0, (
        f"head_dim must be a multiple of 16 for INT8 tensor-core matmul; got {D}"
    )

    sq = _compute_absmax_coarse(q, BLOCK_COARSE, BLOCK_SUB)
    sk = _compute_absmax_coarse(k, BLOCK_COARSE, BLOCK_SUB)
    # Convert tile-absmax to per-tile int8 scaling factor: s = absmax / 127.
    sq = sq / float(INT8_RANGE)
    sk = sk / float(INT8_RANGE)

    Tc = M // BLOCK_COARSE
    bitmap = torch.zeros((B, H, Tc, Tc), dtype=torch.int8, device=q.device)
    grid = (Tc, B * H)
    _admissibility_int8_coarse_kernel[grid](
        q, k,
        sq, sk,
        bitmap,
        M, H, float(D),
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        sq.stride(0), sq.stride(1), sq.stride(2),
        sk.stride(0), sk.stride(1), sk.stride(2),
        bitmap.stride(0), bitmap.stride(1), bitmap.stride(2), bitmap.stride(3),
        BLOCK_COARSE=BLOCK_COARSE, BLOCK_SUB=BLOCK_SUB, BLOCK_D=D,
        # num_stages=1 keeps shmem at single-stage allocation -- the
        # nested sub-matmul loops would otherwise compound shmem past
        # the 100 KB SM86 limit on RTX 3070.  Single-stage is fine
        # because the pre-pass is overwhelmingly compute-bound (16
        # int8 GEMMs per outer iteration), not memory-bound.
        num_stages=1,
        num_warps=4,
    )
    return bitmap


def pure_rrt_forward_sparse_v2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eml_clamp: float = 20.0,
    BLOCK_M: int = 64,
    BLOCK_N: int = 64,
    BLOCK_COARSE: int = BLOCK_COARSE_DEFAULT,
    BLOCK_SUB: int = BLOCK_SUB_DEFAULT,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-sparse forward using the INT8 + strict-error coarse bitmap.

    Returns ``(out, bitmap_coarse)``.  The coarse bitmap is returned
    so the autograd wrapper can save it and reuse it in backward
    without re-running the pre-pass (same trick v1 uses).

    Parameters mirror ``pure_rrt_forward_sparse`` from
    ``rrt_pure_kernel.py`` with two extras:

      BLOCK_COARSE : granularity at which the alive bitmap is built
                     (must be a multiple of BLOCK_M and BLOCK_N).
                     Default 256 -- one coarse-dead bit lets the
                     forward kernel skip 16 fine 64x64 tiles.
      BLOCK_SUB    : INT8 sub-matmul tile size used internally by the
                     admissibility kernel.  Default 64 keeps the int32
                     accumulator at 16 KB.  No effect on the bitmap or
                     the forward output -- it is purely a register-file
                     budget knob.
    """
    assert q.is_cuda and k.is_cuda and v.is_cuda
    assert q.shape == k.shape == v.shape
    assert q.dim() == 4, f"Q/K/V must be (B, H, M, D); got {q.shape}"
    B, H, M, D = q.shape
    assert D in (16, 32, 64, 128, 256), f"head_dim must be a supported power of 2; got {D}"
    assert BLOCK_COARSE % BLOCK_M == 0, (
        f"BLOCK_COARSE ({BLOCK_COARSE}) must be a multiple of BLOCK_M ({BLOCK_M})"
    )
    assert BLOCK_COARSE % BLOCK_N == 0, (
        f"BLOCK_COARSE ({BLOCK_COARSE}) must be a multiple of BLOCK_N ({BLOCK_N})"
    )

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    bitmap = _build_bitmap_v2(q, k, BLOCK_COARSE=BLOCK_COARSE, BLOCK_SUB=BLOCK_SUB)

    out = torch.empty_like(q)
    sm_scale = 1.0 / math.sqrt(D)
    ieee = (q.dtype == torch.float32)

    grid = (triton.cdiv(M, BLOCK_M), B * H)
    _fwd_kernel_sparse_v2[grid](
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
        BLOCK_COARSE=BLOCK_COARSE,
        IEEE=ieee,
    )
    return out, bitmap


def pure_rrt_backward_sparse_v2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dO: torch.Tensor,
    bitmap: torch.Tensor,
    eml_clamp: float = 20.0,
    BLOCK_M: int = 64,
    BLOCK_N: int = 64,
    BLOCK_COARSE: int = BLOCK_COARSE_DEFAULT,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sparse backward using a coarse bitmap.  Reuses the forward's
    bitmap for both dQ and dKdV."""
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
    _bwd_dQ_kernel_sparse_v2[grid_q](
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
        BLOCK_COARSE=BLOCK_COARSE,
        IEEE=ieee,
    )

    grid_kv = (triton.cdiv(M, BLOCK_N), B * H)
    _bwd_dKdV_kernel_sparse_v2[grid_kv](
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
        BLOCK_COARSE=BLOCK_COARSE,
        IEEE=ieee,
    )
    return dQ, dK, dV


class PureRRTKernelSparseV2Fn(torch.autograd.Function):
    """Autograd wrapper for v2 sparse fwd + bwd.

    Saves (Q, K, V, bitmap_coarse) so backward can reuse the same
    coarse bitmap the forward built.  Skipping the bitmap rebuild in
    backward costs a handful of bytes per batch and saves the
    absmax_coarse + INT8-GEMM pre-pass entirely.
    """

    @staticmethod
    def forward(ctx, q, k, v, eml_clamp, BLOCK_M, BLOCK_N, BLOCK_COARSE, BLOCK_SUB):
        out, bitmap = pure_rrt_forward_sparse_v2(
            q, k, v,
            eml_clamp=eml_clamp,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            BLOCK_COARSE=BLOCK_COARSE, BLOCK_SUB=BLOCK_SUB,
        )
        ctx.save_for_backward(q, k, v, bitmap)
        ctx.eml_clamp = float(eml_clamp)
        ctx.BLOCK_M = int(BLOCK_M)
        ctx.BLOCK_N = int(BLOCK_N)
        ctx.BLOCK_COARSE = int(BLOCK_COARSE)
        return out

    @staticmethod
    def backward(ctx, dO):
        q, k, v, bitmap = ctx.saved_tensors
        dQ, dK, dV = pure_rrt_backward_sparse_v2(
            q, k, v, dO, bitmap,
            eml_clamp=ctx.eml_clamp,
            BLOCK_M=ctx.BLOCK_M,
            BLOCK_N=ctx.BLOCK_N,
            BLOCK_COARSE=ctx.BLOCK_COARSE,
        )
        return dQ, dK, dV, None, None, None, None, None


def pure_rrt_attention_sparse_v2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    eml_clamp: float = 20.0,
    BLOCK_M: int = 64,
    BLOCK_N: int = 64,
    BLOCK_COARSE: int = BLOCK_COARSE_DEFAULT,
    BLOCK_SUB: int = BLOCK_SUB_DEFAULT,
) -> torch.Tensor:
    """Public autograd-aware entry point for the v2 INT8 + strict-error
    block-sparse kernel.

    Output is bit-comparable to the dense path within bf16/fp32
    accumulator rounding: tiles the coarse bitmap marks dead are
    mathematically guaranteed to contribute exactly zero (the strict
    error correction makes the bound a strict upper bound on the true
    tile max(s_ij), and a tile with max(s_ij) <= ln(ln(diff_min)) has
    every eta entry collapse to zero under the EML ReLU).

    The only knob that changes the alive set vs v1 is BLOCK_COARSE.
    Smaller coarse tiles -> tighter local bound -> more skip.  256 is
    the empirical sweet spot on the 355M ckpt (see architecture spec § 9).
    """
    return PureRRTKernelSparseV2Fn.apply(
        q, k, v, eml_clamp, BLOCK_M, BLOCK_N, BLOCK_COARSE, BLOCK_SUB,
    )


def estimate_block_skip_ratio_v2(
    bitmap_coarse: torch.Tensor,
    M: int,
    BLOCK_M: int,
    BLOCK_N: int,
    BLOCK_COARSE: int = BLOCK_COARSE_DEFAULT,
) -> dict:
    """Cheap host-side telemetry: given a returned coarse bitmap, the
    sequence length, and the fine-tile sizes, compute the fraction of
    (in-range, causal) fine tiles the kernel skipped.

    Mirrors ``estimate_block_skip_ratio`` from v1; the only difference
    is that one coarse-bit propagates to STEP_Q * STEP_K fine tiles.
    """
    B, H, NQC, NKC = bitmap_coarse.shape
    STEP_Q = BLOCK_COARSE // BLOCK_M
    STEP_K = BLOCK_COARSE // BLOCK_N
    NQT = NQC * STEP_Q
    NKT = NKC * STEP_K
    q_tiles = torch.arange(NQT, device=bitmap_coarse.device).view(NQT, 1)
    k_tiles = torch.arange(NKT, device=bitmap_coarse.device).view(1, NKT)
    causal_tile_mask = (k_tiles * BLOCK_N) < ((q_tiles + 1) * BLOCK_M)

    # Broadcast coarse bitmap to fine grid (one coarse bit -> 16 fine bits).
    fine = (
        bitmap_coarse
        .repeat_interleave(STEP_Q, dim=2)
        .repeat_interleave(STEP_K, dim=3)
    )
    in_range = causal_tile_mask.expand(B, H, NQT, NKT)
    total_in_range = int(in_range.sum().item())
    alive_in_range = int(((fine != 0) & in_range).sum().item())
    skipped = total_in_range - alive_in_range
    skip_ratio = skipped / total_in_range if total_in_range > 0 else 0.0
    return {
        'total_tiles': total_in_range,
        'alive_tiles': alive_in_range,
        'skipped_tiles': skipped,
        'skip_ratio': skip_ratio,
        'block_coarse': BLOCK_COARSE,
        'block_m': BLOCK_M,
        'block_n': BLOCK_N,
    }
