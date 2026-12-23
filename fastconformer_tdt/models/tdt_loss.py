"""Token-and-Duration Transducer (TDT) fp32 forward-backward loss with Triton CUDA acceleration.

Canonical lattice semantics (matching NeMo TDT / Xu et al. 2023 and exact RNN-T at durations=(0, 1)):
- Nodes: (t, u) for t in [0, T_b - 1], u in [0, U_b], plus absorbing TERMINAL.
- Label emission (u < U_b): (t, u) -> (t + d, u + 1) for all d in durations (incl. d = 0),
  valid iff t + d < T_b.
- Blank emission: d = 0 is strictly forbidden; blank duration log-probs are renormalized
  over d > 0. Transitions (t, u) -> (t + d, u) are valid iff t + d < T_b when u < U_b.
  When u == U_b, any blank transition with t + d >= T_b terminates at TERMINAL.

Anti-diagonal parallelism (s = t + u):
- Every TDT transition strictly increases s = t + u by at least 1 (d=0 label: +1, d>0 blank: +d,
  d>0 label: +d+1). Therefore all nodes on the same anti-diagonal s are completely independent
  and can be evaluated in parallel with a pull (gather) DP and zero atomics.

CUDA / T4 (sm_75) acceleration:
- When Triton is available on CUDA (for fp16/bf16/fp32 logits; float64 stays on exact PyTorch
  path for gradcheck), dispatches to 4 race-free fp32 Triton kernels that consume sliced
  non-contiguous JointNetwork views directly and never materialize a full fp32 `(B, T, U+1, V)`
  log-softmax tensor or Python autograd graph.
- Set env var `TDT_DISABLE_TRITON=1` to force the pure-PyTorch anti-diagonal path.
"""

import os
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - optional on CPU-only environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def _validate_tdt_args(
    token_logits: torch.Tensor,
    duration_logits: torch.Tensor,
    durations: Sequence[int],
    reduction: str,
) -> Tuple[int, ...]:
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"Unsupported reduction={reduction!r}; expected 'mean', 'sum', or 'none'.")

    durs = tuple(int(d) for d in durations)
    num_durs = len(durs)
    if num_durs < 2 or durs[0] != 0 or any(d < 0 for d in durs):
        raise ValueError(f"Invalid durations={durs}; expected sorted ints starting with 0.")
    if tuple(sorted(set(durs))) != durs:
        raise ValueError(f"durations must be strictly increasing, got {durs}")
    if duration_logits.shape[-1] != num_durs:
        raise ValueError(
            f"duration_logits last dim ({duration_logits.shape[-1]}) != len(durations) ({num_durs})"
        )
    if token_logits.shape[:3] != duration_logits.shape[:3]:
        raise ValueError(
            f"token_logits shape {tuple(token_logits.shape[:3])} != "
            f"duration_logits shape {tuple(duration_logits.shape[:3])}"
        )
    return durs


def _use_triton_tdt(token_logits: torch.Tensor) -> bool:
    if not _HAS_TRITON or not token_logits.is_cuda:
        return False
    if token_logits.dtype == torch.float64:
        return False
    if os.environ.get("TDT_DISABLE_TRITON", "0") == "1":
        return False
    return True


if _HAS_TRITON:

    @triton.jit
    def _logaddexp(a, b):
        m = tl.maximum(a, b)
        safe_m = tl.where(m == -float("inf"), 0.0, m)
        return tl.where(
            m == -float("inf"),
            -float("inf"),
            safe_m + tl.log(tl.exp(a - safe_m) + tl.exp(b - safe_m)),
        )

    @triton.jit
    def _tdt_log_probs_kernel(
        tok_ptr,
        dur_ptr,
        tgt_ptr,
        enc_lens_ptr,
        tgt_lens_ptr,
        lse_tok_ptr,
        lp_blank_ptr,
        lp_emit_ptr,
        lse_dur_ptr,
        lse_dur_blank_ptr,
        stride_tb,
        stride_tt,
        stride_tu,
        stride_tv,
        stride_db,
        stride_dt,
        stride_du,
        stride_dk,
        stride_yb,
        stride_yu,
        T_max,
        U_plus_1,
        V,
        K,
        blank_id,
        fastemit_lambda,
        BLOCK_V: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tu_stride = T_max * U_plus_1
        tu = pid % tu_stride
        b = pid // tu_stride
        u = tu % U_plus_1
        t = tu // U_plus_1

        enc_len = tl.load(enc_lens_ptr + b)
        tgt_len = tl.load(tgt_lens_ptr + b)
        if t >= enc_len or u > tgt_len:
            return

        b_i64 = b.to(tl.int64)
        t_i64 = t.to(tl.int64)
        u_i64 = u.to(tl.int64)
        tok_row = tok_ptr + b_i64 * stride_tb + t_i64 * stride_tt + u_i64 * stride_tu

        m_i = -float("inf")
        l_i = 0.0
        for v_start in range(0, V, BLOCK_V):
            v_offs = v_start + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            vals = tl.load(
                tok_row + v_offs.to(tl.int64) * stride_tv,
                mask=v_mask,
                other=-float("inf"),
            ).to(tl.float32)
            tile_max = tl.max(vals, axis=0)
            new_max = tl.maximum(m_i, tile_max)
            safe_new = tl.where(new_max == -float("inf"), 0.0, new_max)
            l_i = l_i * tl.exp(m_i - safe_new) + tl.sum(tl.exp(vals - safe_new), axis=0)
            m_i = new_max

        lse_tok = tl.where(m_i == -float("inf"), 0.0, m_i + tl.log(l_i))
        node_idx = pid.to(tl.int64)
        tl.store(lse_tok_ptr + node_idx, lse_tok)

        blank_logit = tl.load(tok_row + blank_id * stride_tv).to(tl.float32)
        tl.store(lp_blank_ptr + node_idx, blank_logit - lse_tok)

        if u < tgt_len:
            y = tl.load(tgt_ptr + b_i64 * stride_yb + u_i64 * stride_yu).to(tl.int64)
            y = tl.maximum(0, tl.minimum(V - 1, y))
            emit_logit = tl.load(tok_row + y * stride_tv).to(tl.float32)
            tl.store(lp_emit_ptr + node_idx, emit_logit - lse_tok + fastemit_lambda)
        else:
            tl.store(lp_emit_ptr + node_idx, -float("inf"))

        dur_row = dur_ptr + b_i64 * stride_db + t_i64 * stride_dt + u_i64 * stride_du
        dm_all = -float("inf")
        dm_pos = -float("inf")
        for k in range(0, K):
            dv = tl.load(dur_row + k * stride_dk).to(tl.float32)
            dm_all = tl.maximum(dm_all, dv)
            if k > 0:
                dm_pos = tl.maximum(dm_pos, dv)

        sd_all = tl.where(dm_all == -float("inf"), 0.0, dm_all)
        sd_pos = tl.where(dm_pos == -float("inf"), 0.0, dm_pos)
        sum_all = 0.0
        sum_pos = 0.0
        for k in range(0, K):
            dv = tl.load(dur_row + k * stride_dk).to(tl.float32)
            sum_all += tl.exp(dv - sd_all)
            if k > 0:
                sum_pos += tl.exp(dv - sd_pos)

        lse_dur = tl.where(dm_all == -float("inf"), 0.0, dm_all + tl.log(sum_all))
        lse_dur_blank = tl.where(dm_pos == -float("inf"), 0.0, dm_pos + tl.log(sum_pos))
        tl.store(lse_dur_ptr + node_idx, lse_dur)
        tl.store(lse_dur_blank_ptr + node_idx, lse_dur_blank)

    @triton.jit
    def _tdt_alpha_kernel(
        dur_ptr,
        durs_ptr,
        enc_lens_ptr,
        tgt_lens_ptr,
        lp_blank_ptr,
        lp_emit_ptr,
        lse_dur_ptr,
        lse_dur_blank_ptr,
        alpha_ptr,
        terminal_ptr,
        stride_db,
        stride_dt,
        stride_du,
        stride_dk,
        T_max,
        U_plus_1,
        K,
        BLOCK_U: tl.constexpr,
    ):
        b = tl.program_id(0)
        t_len = tl.load(enc_lens_ptr + b)
        u_len = tl.load(tgt_lens_ptr + b)
        if t_len <= 0:
            tl.store(terminal_ptr + b, 0.0)
            return

        b_i64 = b.to(tl.int64)
        tu_stride = T_max * U_plus_1
        base_b = b_i64 * tu_stride
        dur_b = dur_ptr + b_i64 * stride_db

        num_diags = t_len + u_len  # max node is (t_len - 1, u_len) -> s = t_len + u_len - 1
        num_u_tiles = tl.cdiv(u_len + 1, BLOCK_U)
        for s in range(0, num_diags):
            for tile_idx in range(0, num_u_tiles):
                u = tile_idx * BLOCK_U + tl.arange(0, BLOCK_U)
                t = s - u
                valid = (u <= u_len) & (t >= 0) & (t < t_len)
                t_i64 = t.to(tl.int64)
                u_i64 = u.to(tl.int64)

                acc = tl.full([BLOCK_U], -float("inf"), tl.float32)
                is_init = valid & (t == 0) & (u == 0)
                acc = tl.where(is_init, 0.0, acc)

                # Incoming d == 0 label: (t, u - 1) -> (t, u)
                m_d0 = valid & (u > 0)
                idx_d0 = base_b + t_i64 * U_plus_1 + (u_i64 - 1)
                a_d0 = tl.load(alpha_ptr + idx_d0, mask=m_d0, other=-float("inf"))
                lpe_d0 = tl.load(lp_emit_ptr + idx_d0, mask=m_d0, other=-float("inf"))
                ld0_d0 = tl.load(lse_dur_ptr + idx_d0, mask=m_d0, other=0.0)
                dv0_d0 = tl.load(
                    dur_b + t_i64 * stride_dt + (u_i64 - 1) * stride_du,
                    mask=m_d0,
                    other=-float("inf"),
                ).to(tl.float32)
                acc = _logaddexp(acc, tl.where(m_d0, a_d0 + lpe_d0 + (dv0_d0 - ld0_d0), -float("inf")))

                # Incoming d > 0 transitions from (t - d, u) [blank] and (t - d, u - 1) [label]
                for k in range(1, K):
                    d = tl.load(durs_ptr + k)
                    t_prev = t - d
                    m_prev = valid & (t_prev >= 0)
                    tp_i64 = t_prev.to(tl.int64)

                    # Blank: (t - d, u) -> (t, u)
                    idx_bp = base_b + tp_i64 * U_plus_1 + u_i64
                    a_bp = tl.load(alpha_ptr + idx_bp, mask=m_prev, other=-float("inf"))
                    lpb_bp = tl.load(lp_blank_ptr + idx_bp, mask=m_prev, other=-float("inf"))
                    ldb_bp = tl.load(lse_dur_blank_ptr + idx_bp, mask=m_prev, other=0.0)
                    dvk_bp = tl.load(
                        dur_b + tp_i64 * stride_dt + u_i64 * stride_du + k * stride_dk,
                        mask=m_prev,
                        other=-float("inf"),
                    ).to(tl.float32)
                    acc = _logaddexp(acc, tl.where(m_prev, a_bp + lpb_bp + (dvk_bp - ldb_bp), -float("inf")))

                    # Label: (t - d, u - 1) -> (t, u)
                    m_ep = m_prev & (u > 0)
                    idx_ep = base_b + tp_i64 * U_plus_1 + (u_i64 - 1)
                    a_ep = tl.load(alpha_ptr + idx_ep, mask=m_ep, other=-float("inf"))
                    lpe_ep = tl.load(lp_emit_ptr + idx_ep, mask=m_ep, other=-float("inf"))
                    ld_ep = tl.load(lse_dur_ptr + idx_ep, mask=m_ep, other=0.0)
                    dvk_ep = tl.load(
                        dur_b + tp_i64 * stride_dt + (u_i64 - 1) * stride_du + k * stride_dk,
                        mask=m_ep,
                        other=-float("inf"),
                    ).to(tl.float32)
                    acc = _logaddexp(acc, tl.where(m_ep, a_ep + lpe_ep + (dvk_ep - ld_ep), -float("inf")))

                out_idx = base_b + t_i64 * U_plus_1 + u_i64
                tl.store(alpha_ptr + out_idx, acc, mask=valid)
            # Ensure all warps' writes for diagonal s are visible before s + 1 reads them
            tl.debug_barrier()

        # Terminal blank transitions at u == u_len when t + d >= t_len
        term = -float("inf")
        u_end_i64 = u_len.to(tl.int64)
        for t in range(0, t_len):
            t_i64 = t.to(tl.int64)
            idx_t = base_b + t_i64 * U_plus_1 + u_end_i64
            a_t = tl.load(alpha_ptr + idx_t)
            lpb_t = tl.load(lp_blank_ptr + idx_t)
            ldb_t = tl.load(lse_dur_blank_ptr + idx_t)
            for k in range(1, K):
                d = tl.load(durs_ptr + k)
                if t + d >= t_len:
                    dvk_t = tl.load(
                        dur_b + t_i64 * stride_dt + u_end_i64 * stride_du + k * stride_dk
                    ).to(tl.float32)
                    term = _logaddexp(term, a_t + lpb_t + (dvk_t - ldb_t))
        tl.store(terminal_ptr + b, term)

    @triton.jit
    def _tdt_backward_kernel(
        dur_ptr,
        durs_ptr,
        enc_lens_ptr,
        tgt_lens_ptr,
        lp_blank_ptr,
        lp_emit_ptr,
        lse_dur_ptr,
        lse_dur_blank_ptr,
        alpha_ptr,
        terminal_ptr,
        beta_ptr,
        g_emit_ptr,
        g_blank_ptr,
        g_dur_ptr,
        grad_scales_ptr,
        stride_db,
        stride_dt,
        stride_du,
        stride_dk,
        stride_gdb,
        stride_gdt,
        stride_gdu,
        stride_gdk,
        T_max,
        U_plus_1,
        K,
        BLOCK_U: tl.constexpr,
    ):
        b = tl.program_id(0)
        t_len = tl.load(enc_lens_ptr + b)
        u_len = tl.load(tgt_lens_ptr + b)
        if t_len <= 0:
            return

        log_z = tl.load(terminal_ptr + b)
        safe_log_z = tl.where(log_z == -float("inf"), 0.0, log_z)
        g_scale = tl.load(grad_scales_ptr + b)
        b_i64 = b.to(tl.int64)
        tu_stride = T_max * U_plus_1
        base_b = b_i64 * tu_stride
        dur_b = dur_ptr + b_i64 * stride_db
        gdur_b = g_dur_ptr + b_i64 * stride_gdb

        num_diags = t_len + u_len
        num_u_tiles = tl.cdiv(u_len + 1, BLOCK_U)
        for step_idx in range(0, num_diags):
            s = num_diags - 1 - step_idx
            for tile_idx in range(0, num_u_tiles):
                u = tile_idx * BLOCK_U + tl.arange(0, BLOCK_U)
                t = s - u
                valid = (u <= u_len) & (t >= 0) & (t < t_len)
                can_emit = valid & (u < u_len)
                is_u_end = valid & (u == u_len)
                t_i64 = t.to(tl.int64)
                u_i64 = u.to(tl.int64)
                cur_idx = base_b + t_i64 * U_plus_1 + u_i64

                alpha_cur = tl.load(alpha_ptr + cur_idx, mask=valid, other=-float("inf"))
                lp_blank_cur = tl.load(lp_blank_ptr + cur_idx, mask=valid, other=-float("inf"))
                lp_emit_cur = tl.load(lp_emit_ptr + cur_idx, mask=can_emit, other=-float("inf"))
                lse_dur_cur = tl.load(lse_dur_ptr + cur_idx, mask=valid, other=0.0)
                lse_durb_cur = tl.load(lse_dur_blank_ptr + cur_idx, mask=valid, other=0.0)

                beta_cur = tl.full([BLOCK_U], -float("inf"), tl.float32)
                p_emit_tot = tl.zeros([BLOCK_U], tl.float32)
                p_blank_tot = tl.zeros([BLOCK_U], tl.float32)

                # Outgoing d == 0 label: (t, u) -> (t, u + 1)
                dv0 = tl.load(
                    dur_b + t_i64 * stride_dt + u_i64 * stride_du,
                    mask=valid,
                    other=-float("inf"),
                ).to(tl.float32)
                lp_dur0 = dv0 - lse_dur_cur
                beta_u1 = tl.load(
                    beta_ptr + base_b + t_i64 * U_plus_1 + (u_i64 + 1),
                    mask=can_emit,
                    other=-float("inf"),
                )
                edge_d0 = lp_emit_cur + lp_dur0 + beta_u1
                beta_cur = _logaddexp(beta_cur, tl.where(can_emit, edge_d0, -float("inf")))
                p_emit_0 = tl.where(can_emit, tl.exp(alpha_cur + edge_d0 - safe_log_z), 0.0)
                p_emit_tot += p_emit_0

                # Pass 1 over k >= 1: accumulate beta, p_emit_tot, p_blank_tot
                for k in range(1, K):
                    d = tl.load(durs_ptr + k)
                    t_next = t + d
                    in_bounds = valid & (t_next < t_len)
                    is_term = is_u_end & (t_next >= t_len)
                    tn_i64 = t_next.to(tl.int64)

                    dvk = tl.load(
                        dur_b + t_i64 * stride_dt + u_i64 * stride_du + k * stride_dk,
                        mask=valid,
                        other=-float("inf"),
                    ).to(tl.float32)
                    lp_dur_k = dvk - lse_dur_cur
                    lp_durb_k = dvk - lse_durb_cur

                    # Blank in-bounds: (t, u) -> (t + d, u)
                    beta_bn = tl.load(
                        beta_ptr + base_b + tn_i64 * U_plus_1 + u_i64,
                        mask=in_bounds,
                        other=-float("inf"),
                    )
                    edge_bk = lp_blank_cur + lp_durb_k + beta_bn
                    beta_cur = _logaddexp(beta_cur, tl.where(in_bounds, edge_bk, -float("inf")))
                    p_blank_k = tl.where(in_bounds, tl.exp(alpha_cur + edge_bk - safe_log_z), 0.0)

                    # Blank terminal: (t, U_b) -> TERMINAL
                    edge_term = lp_blank_cur + lp_durb_k
                    beta_cur = _logaddexp(beta_cur, tl.where(is_term, edge_term, -float("inf")))
                    p_blank_k += tl.where(is_term, tl.exp(alpha_cur + edge_term - safe_log_z), 0.0)
                    p_blank_tot += p_blank_k

                    # Label in-bounds: (t, u) -> (t + d, u + 1)
                    m_ek = in_bounds & (u < u_len)
                    beta_en = tl.load(
                        beta_ptr + base_b + tn_i64 * U_plus_1 + (u_i64 + 1),
                        mask=m_ek,
                        other=-float("inf"),
                    )
                    edge_ek = lp_emit_cur + lp_dur_k + beta_en
                    beta_cur = _logaddexp(beta_cur, tl.where(m_ek, edge_ek, -float("inf")))
                    p_emit_k = tl.where(m_ek, tl.exp(alpha_cur + edge_ek - safe_log_z), 0.0)
                    p_emit_tot += p_emit_k

                tl.store(beta_ptr + cur_idx, beta_cur, mask=valid)
                # Negative sign because loss = -log Z
                tl.store(g_emit_ptr + cur_idx, tl.where(can_emit, -g_scale * p_emit_tot, 0.0), mask=valid)
                tl.store(g_blank_ptr + cur_idx, tl.where(valid, -g_scale * p_blank_tot, 0.0), mask=valid)

                # Pass 2: store duration logit gradients (k = 0 only gets label emission gradient)
                gd0 = g_scale * (p_emit_tot * tl.exp(lp_dur0) - p_emit_0)
                tl.store(gdur_b + t_i64 * stride_gdt + u_i64 * stride_gdu, tl.where(valid, gd0, 0.0), mask=valid)

                for k in range(1, K):
                    d = tl.load(durs_ptr + k)
                    t_next = t + d
                    in_bounds = valid & (t_next < t_len)
                    is_term = is_u_end & (t_next >= t_len)
                    tn_i64 = t_next.to(tl.int64)

                    dvk = tl.load(
                        dur_b + t_i64 * stride_dt + u_i64 * stride_du + k * stride_dk,
                        mask=valid,
                        other=-float("inf"),
                    ).to(tl.float32)
                    lp_dur_k = dvk - lse_dur_cur
                    lp_durb_k = dvk - lse_durb_cur

                    beta_bn = tl.load(
                        beta_ptr + base_b + tn_i64 * U_plus_1 + u_i64,
                        mask=in_bounds,
                        other=-float("inf"),
                    )
                    p_bk = tl.where(
                        in_bounds,
                        tl.exp(alpha_cur + lp_blank_cur + lp_durb_k + beta_bn - safe_log_z),
                        0.0,
                    )
                    p_bk += tl.where(
                        is_term,
                        tl.exp(alpha_cur + lp_blank_cur + lp_durb_k - safe_log_z),
                        0.0,
                    )

                    m_ek = in_bounds & (u < u_len)
                    beta_en = tl.load(
                        beta_ptr + base_b + tn_i64 * U_plus_1 + (u_i64 + 1),
                        mask=m_ek,
                        other=-float("inf"),
                    )
                    p_ek = tl.where(
                        m_ek,
                        tl.exp(alpha_cur + lp_emit_cur + lp_dur_k + beta_en - safe_log_z),
                        0.0,
                    )

                    gdk = g_scale * (
                        (p_emit_tot * tl.exp(lp_dur_k) - p_ek)
                        + (p_blank_tot * tl.exp(lp_durb_k) - p_bk)
                    )
                    tl.store(
                        gdur_b + t_i64 * stride_gdt + u_i64 * stride_gdu + k * stride_gdk,
                        tl.where(valid, gdk, 0.0),
                        mask=valid,
                    )
            tl.debug_barrier()

    @triton.jit
    def _tdt_tok_grad_kernel(
        tok_ptr,
        gtok_ptr,
        tgt_ptr,
        enc_lens_ptr,
        tgt_lens_ptr,
        lse_tok_ptr,
        g_emit_ptr,
        g_blank_ptr,
        stride_tb,
        stride_tt,
        stride_tu,
        stride_tv,
        stride_gb,
        stride_gt,
        stride_gu,
        stride_gv,
        stride_yb,
        stride_yu,
        T_max,
        U_plus_1,
        V,
        blank_id,
        BLOCK_V: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tu_stride = T_max * U_plus_1
        tu = pid % tu_stride
        b = pid // tu_stride
        u = tu % U_plus_1
        t = tu // U_plus_1

        enc_len = tl.load(enc_lens_ptr + b)
        tgt_len = tl.load(tgt_lens_ptr + b)
        b_i64 = b.to(tl.int64)
        t_i64 = t.to(tl.int64)
        u_i64 = u.to(tl.int64)
        gtok_row = gtok_ptr + b_i64 * stride_gb + t_i64 * stride_gt + u_i64 * stride_gu

        if t >= enc_len or u > tgt_len:
            zeros = tl.zeros([BLOCK_V], dtype=tl.float32).to(gtok_ptr.dtype.element_ty)
            for v_start in range(0, V, BLOCK_V):
                v_offs = v_start + tl.arange(0, BLOCK_V)
                tl.store(gtok_row + v_offs.to(tl.int64) * stride_gv, zeros, mask=v_offs < V)
            return

        node_idx = pid.to(tl.int64)
        lse_tok = tl.load(lse_tok_ptr + node_idx)
        g_emit = tl.load(g_emit_ptr + node_idx)
        g_blank = tl.load(g_blank_ptr + node_idx)
        s_tok = g_emit + g_blank
        has_emit = u < tgt_len
        y_u = -1
        if has_emit:
            y_raw = tl.load(tgt_ptr + b_i64 * stride_yb + u_i64 * stride_yu).to(tl.int64)
            y_u = tl.maximum(0, tl.minimum(V - 1, y_raw)).to(tl.int32)

        tok_row = tok_ptr + b_i64 * stride_tb + t_i64 * stride_tt + u_i64 * stride_tu
        for v_start in range(0, V, BLOCK_V):
            v_offs = v_start + tl.arange(0, BLOCK_V)
            v_mask = v_offs < V
            vals = tl.load(
                tok_row + v_offs.to(tl.int64) * stride_tv,
                mask=v_mask,
                other=-float("inf"),
            ).to(tl.float32)
            probs = tl.exp(vals - lse_tok)
            grad = -s_tok * probs
            grad = tl.where(v_offs == blank_id, grad + g_blank, grad)
            if has_emit:
                grad = tl.where(v_offs == y_u, grad + g_emit, grad)
            tl.store(
                gtok_row + v_offs.to(tl.int64) * stride_gv,
                grad.to(gtok_ptr.dtype.element_ty),
                mask=v_mask,
            )

    class _TDTLossTritonFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            token_logits: torch.Tensor,
            duration_logits: torch.Tensor,
            targets: torch.Tensor,
            enc_lengths: torch.Tensor,
            target_lengths: torch.Tensor,
            durations: Tuple[int, ...],
            blank_id: int,
            fastemit_lambda: float,
            reduction: str,
        ) -> torch.Tensor:
            batch_size, max_t, u_plus_1, vocab_size = token_logits.shape
            num_durs = len(durations)
            device = token_logits.device

            enc_lens = enc_lengths.to(device=device, dtype=torch.int32).contiguous()
            tgt_lens = target_lengths.to(device=device, dtype=torch.int32).contiguous()
            tgt_c = targets.to(device=device, dtype=torch.int64).contiguous()
            if tgt_c.shape[1] == 0:
                tgt_c = torch.zeros((batch_size, 1), device=device, dtype=torch.int64)
            durs_t = torch.tensor(durations, device=device, dtype=torch.int32)

            lse_tok = torch.empty((batch_size, max_t, u_plus_1), device=device, dtype=torch.float32)
            lp_blank = torch.empty((batch_size, max_t, u_plus_1), device=device, dtype=torch.float32)
            lp_emit = torch.empty((batch_size, max_t, u_plus_1), device=device, dtype=torch.float32)
            lse_dur = torch.empty((batch_size, max_t, u_plus_1), device=device, dtype=torch.float32)
            lse_dur_blank = torch.empty((batch_size, max_t, u_plus_1), device=device, dtype=torch.float32)
            alpha = torch.full((batch_size, max_t, u_plus_1), float("-inf"), device=device, dtype=torch.float32)
            terminal = torch.zeros((batch_size,), device=device, dtype=torch.float32)

            n_nodes = batch_size * max_t * u_plus_1
            if n_nodes > 0:
                _tdt_log_probs_kernel[(n_nodes,)](
                    token_logits,
                    duration_logits,
                    tgt_c,
                    enc_lens,
                    tgt_lens,
                    lse_tok,
                    lp_blank,
                    lp_emit,
                    lse_dur,
                    lse_dur_blank,
                    *token_logits.stride(),
                    *duration_logits.stride(),
                    tgt_c.stride(0),
                    tgt_c.stride(1),
                    max_t,
                    u_plus_1,
                    vocab_size,
                    num_durs,
                    int(blank_id),
                    float(fastemit_lambda),
                    BLOCK_V=512,
                    num_warps=4,
                )
                _tdt_alpha_kernel[(batch_size,)](
                    duration_logits,
                    durs_t,
                    enc_lens,
                    tgt_lens,
                    lp_blank,
                    lp_emit,
                    lse_dur,
                    lse_dur_blank,
                    alpha,
                    terminal,
                    *duration_logits.stride(),
                    max_t,
                    u_plus_1,
                    num_durs,
                    BLOCK_U=128,
                    num_warps=4,
                )

            losses = torch.where(enc_lens > 0, -terminal, torch.zeros_like(terminal))

            ctx.save_for_backward(
                token_logits,
                duration_logits,
                tgt_c,
                enc_lens,
                tgt_lens,
                durs_t,
                lse_tok,
                lp_blank,
                lp_emit,
                lse_dur,
                lse_dur_blank,
                alpha,
                terminal,
            )
            ctx.blank_id = int(blank_id)
            ctx.reduction = reduction
            ctx.orig_tok_dtype = token_logits.dtype
            ctx.orig_dur_dtype = duration_logits.dtype

            if reduction == "none":
                return losses
            if reduction == "sum":
                return losses.sum()
            valid_count = (enc_lens > 0).sum().clamp(min=1).to(dtype=torch.float32)
            return losses.sum() / valid_count

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            (
                token_logits,
                duration_logits,
                tgt_c,
                enc_lens,
                tgt_lens,
                durs_t,
                lse_tok,
                lp_blank,
                lp_emit,
                lse_dur,
                lse_dur_blank,
                alpha,
                terminal,
            ) = ctx.saved_tensors

            batch_size, max_t, u_plus_1, vocab_size = token_logits.shape
            num_durs = duration_logits.shape[-1]
            device = token_logits.device
            reduction = ctx.reduction

            g_out_f = grad_output.to(device=device, dtype=torch.float32)
            if reduction == "none":
                grad_scales = g_out_f.contiguous()
            elif reduction == "sum":
                grad_scales = g_out_f.expand(batch_size).contiguous()
            else:
                valid_count = (enc_lens > 0).sum().clamp(min=1).to(dtype=torch.float32)
                grad_scales = (g_out_f / valid_count).expand(batch_size).contiguous()
            grad_scales = torch.where(enc_lens > 0, grad_scales, torch.zeros_like(grad_scales))

            need_tok = ctx.needs_input_grad[0]
            need_dur = ctx.needs_input_grad[1]
            if not (need_tok or need_dur):
                return (None,) * 9

            n_nodes = batch_size * max_t * u_plus_1
            if n_nodes == 0:
                d_tok = torch.zeros_like(token_logits) if need_tok else None
                d_dur = torch.zeros_like(duration_logits) if need_dur else None
                return d_tok, d_dur, None, None, None, None, None, None, None

            beta = torch.full((batch_size, max_t, u_plus_1), float("-inf"), device=device, dtype=torch.float32)
            g_emit = torch.zeros((batch_size, max_t, u_plus_1), device=device, dtype=torch.float32)
            g_blank = torch.zeros((batch_size, max_t, u_plus_1), device=device, dtype=torch.float32)
            g_dur_f = torch.zeros((batch_size, max_t, u_plus_1, num_durs), device=device, dtype=torch.float32)

            _tdt_backward_kernel[(batch_size,)](
                duration_logits,
                durs_t,
                enc_lens,
                tgt_lens,
                lp_blank,
                lp_emit,
                lse_dur,
                lse_dur_blank,
                alpha,
                terminal,
                beta,
                g_emit,
                g_blank,
                g_dur_f,
                grad_scales,
                *duration_logits.stride(),
                *g_dur_f.stride(),
                max_t,
                u_plus_1,
                num_durs,
                BLOCK_U=128,
                num_warps=4,
            )

            d_dur_logits = g_dur_f.to(dtype=ctx.orig_dur_dtype) if need_dur else None
            d_tok_logits = None
            if need_tok:
                d_tok_logits = torch.empty(
                    (batch_size, max_t, u_plus_1, vocab_size),
                    device=device,
                    dtype=ctx.orig_tok_dtype,
                )
                _tdt_tok_grad_kernel[(n_nodes,)](
                    token_logits,
                    d_tok_logits,
                    tgt_c,
                    enc_lens,
                    tgt_lens,
                    lse_tok,
                    g_emit,
                    g_blank,
                    *token_logits.stride(),
                    *d_tok_logits.stride(),
                    tgt_c.stride(0),
                    tgt_c.stride(1),
                    max_t,
                    u_plus_1,
                    vocab_size,
                    ctx.blank_id,
                    BLOCK_V=512,
                    num_warps=4,
                )

            return d_tok_logits, d_dur_logits, None, None, None, None, None, None, None


class _TDTLossAnalyticFn(torch.autograd.Function):
    """Exact analytic anti-diagonal TDT loss in PyTorch (mirrors Triton kernels 1:1).

    Used on CPU, for float64 gradcheck, and as a non-Triton GPU fallback.
    """

    @staticmethod
    def forward(
        ctx,
        token_logits: torch.Tensor,
        duration_logits: torch.Tensor,
        targets: torch.Tensor,
        enc_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
        durations: Tuple[int, ...],
        blank_id: int,
        fastemit_lambda: float,
        reduction: str,
    ) -> torch.Tensor:
        batch_size, max_t, u_plus_1, vocab_size = token_logits.shape
        max_u = u_plus_1 - 1
        num_durs = len(durations)
        device = token_logits.device
        compute_dtype = torch.float64 if token_logits.dtype == torch.float64 else torch.float32

        with torch.no_grad():
            tok_f = token_logits.to(dtype=compute_dtype)
            dur_f = duration_logits.to(dtype=compute_dtype)
            neg_inf = torch.tensor(float("-inf"), dtype=compute_dtype, device=device)

            lse_tok = torch.logsumexp(tok_f, dim=-1)  # (B, T, U+1)
            lp_blank = tok_f[:, :, :, blank_id] - lse_tok

            safe_targets = targets.to(device=device, dtype=torch.long).clamp(min=0, max=vocab_size - 1)
            lp_emit = torch.full((batch_size, max_t, u_plus_1), float("-inf"), dtype=compute_dtype, device=device)
            if max_u > 0:
                gather_idx = safe_targets.view(batch_size, 1, max_u, 1).expand(batch_size, max_t, max_u, 1)
                emit_logits = torch.gather(tok_f[:, :, :max_u, :], dim=-1, index=gather_idx).squeeze(-1)
                lp_emit[:, :, :max_u] = emit_logits - lse_tok[:, :, :max_u] + float(fastemit_lambda)

            lse_dur = torch.logsumexp(dur_f, dim=-1)  # (B, T, U+1)
            lp_dur = dur_f - lse_dur.unsqueeze(-1)
            lse_dur_blank = torch.logsumexp(dur_f[:, :, :, 1:], dim=-1)
            lp_dur_blank = dur_f - lse_dur_blank.unsqueeze(-1)
            lp_dur_blank[:, :, :, 0] = neg_inf

            enc_lens = enc_lengths.to(device=device, dtype=torch.long)
            tgt_lens = target_lengths.to(device=device, dtype=torch.long)
            t_grid = torch.arange(max_t, device=device, dtype=torch.long).view(1, max_t, 1)
            u_grid = torch.arange(u_plus_1, device=device, dtype=torch.long).view(1, 1, u_plus_1)
            valid_nodes = (t_grid < enc_lens.view(batch_size, 1, 1)) & (u_grid <= tgt_lens.view(batch_size, 1, 1))
            can_emit_nodes = valid_nodes & (u_grid < tgt_lens.view(batch_size, 1, 1))

            alpha = torch.full((batch_size, max_t, u_plus_1), float("-inf"), dtype=compute_dtype, device=device)
            max_diag = int((enc_lens + tgt_lens).max().item()) if batch_size > 0 else 0
            u_idx = torch.arange(u_plus_1, device=device, dtype=torch.long).unsqueeze(0)  # (1, U+1)
            b_idx = torch.arange(batch_size, device=device, dtype=torch.long).unsqueeze(1)  # (B, 1)
            zero_vec = torch.zeros((batch_size, u_plus_1), dtype=compute_dtype, device=device)
            neg_inf_vec = torch.full((batch_size, u_plus_1), float("-inf"), dtype=compute_dtype, device=device)

            # Forward pull sweep over anti-diagonals s = t + u
            for s in range(max_diag):
                t_idx = s - u_idx  # (1, U+1)
                valid = (t_idx >= 0) & (t_idx < enc_lens.unsqueeze(1)) & (u_idx <= tgt_lens.unsqueeze(1))
                if not bool(valid.any().item()):
                    continue
                t_safe = t_idx.clamp(min=0, max=max(0, max_t - 1))
                acc = torch.where(valid & (t_idx == 0) & (u_idx == 0), zero_vec, neg_inf_vec)

                # Incoming d == 0 label: (t, u - 1) -> (t, u)
                if max_u > 0:
                    m_d0 = valid & (u_idx > 0)
                    u_prev = (u_idx - 1).clamp(min=0)
                    val_d0 = (
                        alpha[b_idx, t_safe, u_prev]
                        + lp_emit[b_idx, t_safe, u_prev]
                        + lp_dur[b_idx, t_safe, u_prev, 0]
                    )
                    acc = torch.logaddexp(acc, torch.where(m_d0, val_d0, neg_inf_vec))

                # Incoming d > 0 transitions
                for k in range(1, num_durs):
                    d = durations[k]
                    t_prev = t_idx - d
                    m_prev = valid & (t_prev >= 0)
                    tp_safe = t_prev.clamp(min=0, max=max(0, max_t - 1))
                    val_b = (
                        alpha[b_idx, tp_safe, u_idx]
                        + lp_blank[b_idx, tp_safe, u_idx]
                        + lp_dur_blank[b_idx, tp_safe, u_idx, k]
                    )
                    acc = torch.logaddexp(acc, torch.where(m_prev, val_b, neg_inf_vec))

                    if max_u > 0:
                        m_ep = m_prev & (u_idx > 0)
                        u_prev = (u_idx - 1).clamp(min=0)
                        val_e = (
                            alpha[b_idx, tp_safe, u_prev]
                            + lp_emit[b_idx, tp_safe, u_prev]
                            + lp_dur[b_idx, tp_safe, u_prev, k]
                        )
                        acc = torch.logaddexp(acc, torch.where(m_ep, val_e, neg_inf_vec))

                # Scatter onto diagonal s (each (b, u) maps to distinct t = s - u)
                alpha_diag = alpha[b_idx, t_safe, u_idx]
                alpha[b_idx, t_safe, u_idx] = torch.where(valid, acc, alpha_diag)

            # Terminal blank transitions at u == U_b when t + d >= T_b
            terminal = torch.full((batch_size,), float("-inf"), dtype=compute_dtype, device=device)
            if max_t > 0:
                safe_u_end = tgt_lens.clamp(min=0, max=max_u).view(batch_size, 1)
                a_end = torch.gather(alpha, 2, safe_u_end.unsqueeze(1).expand(batch_size, max_t, 1)).squeeze(-1)
                lpb_end = torch.gather(lp_blank, 2, safe_u_end.unsqueeze(1).expand(batch_size, max_t, 1)).squeeze(-1)
                t_vec = torch.arange(max_t, device=device, dtype=torch.long).unsqueeze(0)
                t_valid_end = t_vec < enc_lens.unsqueeze(1)
                for k in range(1, num_durs):
                    d = durations[k]
                    lpdb_end = torch.gather(
                        lp_dur_blank[:, :, :, k], 2, safe_u_end.unsqueeze(1).expand(batch_size, max_t, 1)
                    ).squeeze(-1)
                    is_term = t_valid_end & (t_vec + d >= enc_lens.unsqueeze(1)) & (enc_lens.unsqueeze(1) > 0)
                    contrib = torch.where(is_term, a_end + lpb_end + lpdb_end, neg_inf)
                    terminal = torch.logaddexp(terminal, torch.logsumexp(contrib, dim=1))

            losses = torch.where(enc_lens > 0, -terminal, torch.zeros_like(terminal))

        ctx.save_for_backward(
            tok_f,
            dur_f,
            safe_targets,
            enc_lens,
            tgt_lens,
            lse_tok,
            lp_blank,
            lp_emit,
            lp_dur,
            lp_dur_blank,
            alpha,
            terminal,
            valid_nodes,
            can_emit_nodes,
        )
        ctx.durations = durations
        ctx.blank_id = int(blank_id)
        ctx.reduction = reduction
        ctx.orig_tok_dtype = token_logits.dtype
        ctx.orig_dur_dtype = duration_logits.dtype
        ctx.compute_dtype = compute_dtype

        if reduction == "none":
            return losses
        if reduction == "sum":
            return losses.sum()
        valid_count = (enc_lens > 0).sum().clamp(min=1).to(dtype=compute_dtype)
        return losses.sum() / valid_count

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (
            tok_f,
            dur_f,
            safe_targets,
            enc_lens,
            tgt_lens,
            lse_tok,
            lp_blank,
            lp_emit,
            lp_dur,
            lp_dur_blank,
            alpha,
            terminal,
            valid_nodes,
            can_emit_nodes,
        ) = ctx.saved_tensors
        durations = ctx.durations
        num_durs = len(durations)
        compute_dtype = ctx.compute_dtype
        batch_size, max_t, u_plus_1, vocab_size = tok_f.shape
        max_u = u_plus_1 - 1
        device = tok_f.device

        need_tok = ctx.needs_input_grad[0]
        need_dur = ctx.needs_input_grad[1]
        if not (need_tok or need_dur):
            return (None,) * 9

        g_out = grad_output.to(device=device, dtype=compute_dtype)
        if ctx.reduction == "none":
            grad_scales = g_out
        elif ctx.reduction == "sum":
            grad_scales = g_out.expand(batch_size)
        else:
            valid_count = (enc_lens > 0).sum().clamp(min=1).to(dtype=compute_dtype)
            grad_scales = (g_out / valid_count).expand(batch_size)
        grad_scales = torch.where(enc_lens > 0, grad_scales, torch.zeros_like(grad_scales))

        with torch.no_grad():
            neg_inf = torch.tensor(float("-inf"), dtype=compute_dtype, device=device)
            safe_log_z = torch.where(terminal == neg_inf, torch.zeros_like(terminal), terminal).unsqueeze(1)

            beta = torch.full((batch_size, max_t, u_plus_1), float("-inf"), dtype=compute_dtype, device=device)
            p_emit_tot = torch.zeros((batch_size, max_t, u_plus_1), dtype=compute_dtype, device=device)
            p_blank_tot = torch.zeros((batch_size, max_t, u_plus_1), dtype=compute_dtype, device=device)
            g_dur_f = torch.zeros((batch_size, max_t, u_plus_1, num_durs), dtype=compute_dtype, device=device)

            max_diag = int((enc_lens + tgt_lens).max().item()) if batch_size > 0 else 0
            u_idx = torch.arange(u_plus_1, device=device, dtype=torch.long).unsqueeze(0)
            b_idx = torch.arange(batch_size, device=device, dtype=torch.long).unsqueeze(1)
            neg_inf_vec = torch.full((batch_size, u_plus_1), float("-inf"), dtype=compute_dtype, device=device)
            zero_vec = torch.zeros((batch_size, u_plus_1), dtype=compute_dtype, device=device)

            for s in range(max_diag - 1, -1, -1):
                t_idx = s - u_idx
                valid = (t_idx >= 0) & (t_idx < enc_lens.unsqueeze(1)) & (u_idx <= tgt_lens.unsqueeze(1))
                if not bool(valid.any().item()):
                    continue
                can_emit = valid & (u_idx < tgt_lens.unsqueeze(1))
                is_u_end = valid & (u_idx == tgt_lens.unsqueeze(1))
                t_safe = t_idx.clamp(min=0, max=max(0, max_t - 1))

                alpha_c = alpha[b_idx, t_safe, u_idx]
                lpb_c = lp_blank[b_idx, t_safe, u_idx]
                lpe_c = lp_emit[b_idx, t_safe, u_idx]

                beta_c = neg_inf_vec
                pe_tot = zero_vec
                pb_tot = zero_vec

                # Outgoing d == 0 label: (t, u) -> (t, u + 1)
                p_emit_0 = zero_vec
                lp_dur0 = lp_dur[b_idx, t_safe, u_idx, 0]
                if max_u > 0:
                    u_next = (u_idx + 1).clamp(max=max_u)
                    edge_0 = lpe_c + lp_dur0 + beta[b_idx, t_safe, u_next]
                    beta_c = torch.logaddexp(beta_c, torch.where(can_emit, edge_0, neg_inf_vec))
                    p_emit_0 = torch.where(can_emit, torch.exp(alpha_c + edge_0 - safe_log_z), zero_vec)
                    pe_tot = pe_tot + p_emit_0

                p_bk_list: List[torch.Tensor] = []
                p_ek_list: List[torch.Tensor] = []
                for k in range(1, num_durs):
                    d = durations[k]
                    t_next = t_idx + d
                    in_bounds = valid & (t_next < enc_lens.unsqueeze(1))
                    is_term = is_u_end & (t_next >= enc_lens.unsqueeze(1))
                    tn_safe = t_next.clamp(min=0, max=max(0, max_t - 1))

                    lp_dur_k = lp_dur[b_idx, t_safe, u_idx, k]
                    lp_durb_k = lp_dur_blank[b_idx, t_safe, u_idx, k]

                    edge_bk = lpb_c + lp_durb_k + beta[b_idx, tn_safe, u_idx]
                    beta_c = torch.logaddexp(beta_c, torch.where(in_bounds, edge_bk, neg_inf_vec))
                    p_bk = torch.where(in_bounds, torch.exp(alpha_c + edge_bk - safe_log_z), zero_vec)

                    edge_term = lpb_c + lp_durb_k
                    beta_c = torch.logaddexp(beta_c, torch.where(is_term, edge_term, neg_inf_vec))
                    p_bk = p_bk + torch.where(is_term, torch.exp(alpha_c + edge_term - safe_log_z), zero_vec)
                    pb_tot = pb_tot + p_bk
                    p_bk_list.append(p_bk)

                    p_ek = zero_vec
                    if max_u > 0:
                        m_ek = in_bounds & (u_idx < tgt_lens.unsqueeze(1))
                        u_next = (u_idx + 1).clamp(max=max_u)
                        edge_ek = lpe_c + lp_dur_k + beta[b_idx, tn_safe, u_next]
                        beta_c = torch.logaddexp(beta_c, torch.where(m_ek, edge_ek, neg_inf_vec))
                        p_ek = torch.where(m_ek, torch.exp(alpha_c + edge_ek - safe_log_z), zero_vec)
                        pe_tot = pe_tot + p_ek
                    p_ek_list.append(p_ek)

                beta[b_idx, t_safe, u_idx] = torch.where(valid, beta_c, beta[b_idx, t_safe, u_idx])
                p_emit_tot[b_idx, t_safe, u_idx] = torch.where(can_emit, pe_tot, p_emit_tot[b_idx, t_safe, u_idx])
                p_blank_tot[b_idx, t_safe, u_idx] = torch.where(valid, pb_tot, p_blank_tot[b_idx, t_safe, u_idx])

                if need_dur:
                    gs = grad_scales.unsqueeze(1)
                    gd0 = gs * (pe_tot * torch.exp(lp_dur0) - p_emit_0)
                    g_dur_f[b_idx, t_safe, u_idx, 0] = torch.where(valid, gd0, g_dur_f[b_idx, t_safe, u_idx, 0])
                    for idx_pos, k in enumerate(range(1, num_durs)):
                        lp_dur_k = lp_dur[b_idx, t_safe, u_idx, k]
                        lp_durb_k = lp_dur_blank[b_idx, t_safe, u_idx, k]
                        gdk = gs * (
                            (pe_tot * torch.exp(lp_dur_k) - p_ek_list[idx_pos])
                            + (pb_tot * torch.exp(lp_durb_k) - p_bk_list[idx_pos])
                        )
                        g_dur_f[b_idx, t_safe, u_idx, k] = torch.where(valid, gdk, g_dur_f[b_idx, t_safe, u_idx, k])

            d_dur_logits = g_dur_f.to(dtype=ctx.orig_dur_dtype) if need_dur else None
            d_tok_logits = None
            if need_tok:
                gs3 = grad_scales.view(batch_size, 1, 1)
                g_emit = torch.where(can_emit_nodes, -gs3 * p_emit_tot, torch.zeros_like(p_emit_tot))
                g_blank = torch.where(valid_nodes, -gs3 * p_blank_tot, torch.zeros_like(p_blank_tot))
                s_tok = (g_emit + g_blank).unsqueeze(-1)
                probs = torch.exp(tok_f - lse_tok.unsqueeze(-1))
                gtok_f = -s_tok * probs
                gtok_f[:, :, :, ctx.blank_id] += g_blank
                if max_u > 0:
                    gtok_f[:, :, :max_u, :].scatter_add_(
                        dim=-1,
                        index=safe_targets.view(batch_size, 1, max_u, 1).expand(batch_size, max_t, max_u, 1),
                        src=g_emit[:, :, :max_u].unsqueeze(-1),
                    )
                gtok_f = gtok_f * valid_nodes.unsqueeze(-1).to(dtype=compute_dtype)
                d_tok_logits = gtok_f.to(dtype=ctx.orig_tok_dtype)

        return d_tok_logits, d_dur_logits, None, None, None, None, None, None, None


def tdt_loss_fp32(
    token_logits: torch.Tensor,
    duration_logits: torch.Tensor,
    targets: torch.Tensor,
    enc_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    durations: Sequence[int] = (0, 1, 2, 3, 4),
    blank_id: int = 0,
    fastemit_lambda: float = 0.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Compute exact TDT negative log-likelihood loss in fp32 (preserving float64 for gradcheck).

    Uses fused anti-diagonal Triton CUDA kernels when running on CUDA (including Turing T4 sm_75)
    for fp16/bf16/fp32 logits, and exact analytic anti-diagonal PyTorch otherwise.

    Args:
        token_logits: (B, T, U_max + 1, V)
        duration_logits: (B, T, U_max + 1, K)
        targets: (B, U_max) non-blank token IDs
        enc_lengths: (B,) valid encoder frame counts T_b
        target_lengths: (B,) valid target token counts U_b
        durations: strictly increasing non-negative ints including 0 and at least one > 0
        blank_id: index of <blank> token
        fastemit_lambda: optional FastEmit label regularization bonus (>= 0)
        reduction: "mean" (per utterance), "sum", or "none"
    """
    durs = _validate_tdt_args(token_logits, duration_logits, durations, reduction)
    if _use_triton_tdt(token_logits):
        return _TDTLossTritonFn.apply(
            token_logits,
            duration_logits,
            targets,
            enc_lengths,
            target_lengths,
            durs,
            int(blank_id),
            float(fastemit_lambda),
            reduction,
        )
    return _TDTLossAnalyticFn.apply(
        token_logits,
        duration_logits,
        targets,
        enc_lengths,
        target_lengths,
        durs,
        int(blank_id),
        float(fastemit_lambda),
        reduction,
    )
