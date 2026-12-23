"""Verification tests for TDT analytic/Triton loss, chunked WY GDN-2 scan, and T4 optim dispatch."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from fastconformer_tdt.models.gdn2 import GatedDeltaNet2
from fastconformer_tdt.models.tdt_loss import (
    _HAS_TRITON,
    _TDTLossAnalyticFn,
    _tdt_alpha_kernel,
    _tdt_backward_kernel,
    _tdt_log_probs_kernel,
    _tdt_tok_grad_kernel,
    tdt_loss_fp32,
)
from fastconformer_tdt.training.optim import polar_express


def _naive_tdt_loss(
    token_logits: torch.Tensor,
    duration_logits: torch.Tensor,
    targets: torch.Tensor,
    enc_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    durations=(0, 1, 2, 3, 4),
    blank_id: int = 0,
    fastemit_lambda: float = 0.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Original naive PyTorch reference implementation for cross-checking."""
    batch_size, max_t, u_plus_1, vocab_size = token_logits.shape
    max_u = u_plus_1 - 1
    num_durs = len(durations)
    device = token_logits.device
    compute_dtype = torch.float64 if token_logits.dtype == torch.float64 else torch.float32
    neg_inf = torch.tensor(float("-inf"), dtype=compute_dtype, device=device)
    zero = torch.tensor(0.0, dtype=compute_dtype, device=device)

    tok_f = token_logits.to(dtype=compute_dtype)
    dur_f = duration_logits.to(dtype=compute_dtype)
    log_p_tok = F.log_softmax(tok_f, dim=-1)
    log_p_dur = F.log_softmax(dur_f, dim=-1)
    dur_zero_mask = torch.tensor([d == 0 for d in durations], device=device, dtype=torch.bool)
    log_p_dur_blank = F.log_softmax(
        dur_f.masked_fill(dur_zero_mask.view(1, 1, 1, num_durs), neg_inf), dim=-1
    )

    safe_targets = targets.clamp(min=0, max=vocab_size - 1)
    if max_u > 0:
        gather_idx = safe_targets.view(batch_size, 1, max_u, 1).expand(batch_size, max_t, max_u, 1)
        log_p_emit_tok = torch.gather(log_p_tok[:, :, :max_u, :], dim=-1, index=gather_idx).squeeze(-1)
        if fastemit_lambda > 0.0:
            log_p_emit_tok = log_p_emit_tok + float(fastemit_lambda)
    else:
        log_p_emit_tok = torch.empty((batch_size, max_t, 0), dtype=compute_dtype, device=device)
    log_p_blank_tok = log_p_tok[:, :, :, blank_id]

    enc_lens = enc_lengths.to(device=device, dtype=torch.long)
    tgt_lens = target_lengths.to(device=device, dtype=torch.long)
    u_grid = torch.arange(u_plus_1, device=device, dtype=torch.long).unsqueeze(0)
    valid_u_all = u_grid <= tgt_lens.unsqueeze(1)
    valid_u_emit = u_grid[:, :max_u] < tgt_lens.unsqueeze(1) if max_u > 0 else None

    alpha_rows = [
        torch.full((batch_size, u_plus_1), float("-inf"), dtype=compute_dtype, device=device)
        for _ in range(max_t)
    ]
    if max_t > 0:
        init_row = torch.full((batch_size, u_plus_1), float("-inf"), dtype=compute_dtype, device=device)
        init_row = torch.where((u_grid == 0) & (enc_lens.unsqueeze(1) > 0), zero, init_row)
        alpha_rows[0] = init_row

    terminal = torch.full((batch_size,), float("-inf"), dtype=compute_dtype, device=device)
    for t in range(max_t):
        t_valid = t < enc_lens
        if not bool(t_valid.any().item()):
            continue
        cur = alpha_rows[t]
        if max_u > 0:
            lp_d0 = log_p_emit_tok[:, t, :] + log_p_dur[:, t, :max_u, 0]
            cols = [cur[:, 0]]
            for u in range(max_u):
                can_emit = t_valid & valid_u_emit[:, u]
                step_val = torch.where(can_emit, cols[u] + lp_d0[:, u], neg_inf)
                cols.append(torch.logaddexp(cur[:, u + 1], step_val))
            cur = torch.stack(cols, dim=1)
            alpha_rows[t] = cur

        blank_tok_t = log_p_blank_tok[:, t, :]
        for k, d in enumerate(durations):
            if d == 0:
                continue
            t_next = t + d
            in_bounds = t_valid & (t_next < enc_lens)
            is_terminal = t_valid & (t_next >= enc_lens)
            lp_blank_d = blank_tok_t + log_p_dur_blank[:, t, :, k]
            if bool(in_bounds.any().item()) and t_next < max_t:
                blank_contrib = torch.where(in_bounds.unsqueeze(1) & valid_u_all, cur + lp_blank_d, neg_inf)
                alpha_rows[t_next] = torch.logaddexp(alpha_rows[t_next], blank_contrib)
            if bool(is_terminal.any().item()):
                safe_u = tgt_lens.clamp(min=0, max=max_u)
                cur_u_end = torch.gather(cur, dim=1, index=safe_u.unsqueeze(1)).squeeze(1)
                lp_term = torch.gather(lp_blank_d, dim=1, index=safe_u.unsqueeze(1)).squeeze(1)
                term_contrib = torch.where(is_terminal, cur_u_end + lp_term, neg_inf)
                terminal = torch.logaddexp(terminal, term_contrib)
            if max_u > 0 and bool(in_bounds.any().item()) and t_next < max_t:
                lp_emit_d = log_p_emit_tok[:, t, :] + log_p_dur[:, t, :max_u, k]
                emit_contrib = torch.where(in_bounds.unsqueeze(1) & valid_u_emit, cur[:, :max_u] + lp_emit_d, neg_inf)
                padded_emit = torch.cat(
                    [torch.full((batch_size, 1), float("-inf"), dtype=compute_dtype, device=device), emit_contrib],
                    dim=1,
                )
                alpha_rows[t_next] = torch.logaddexp(alpha_rows[t_next], padded_emit)

    losses = torch.where(enc_lens > 0, -terminal, torch.zeros_like(terminal))
    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    return losses.sum() / (enc_lens > 0).sum().clamp(min=1).to(dtype=compute_dtype)


@pytest.mark.parametrize("durations", [(0, 1), (0, 1, 2), (0, 1, 2, 3, 4)])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("fastemit_lambda", [0.0, 0.05])
def test_tdt_analytic_matches_naive_forward_and_backward(durations, reduction, fastemit_lambda):
    torch.manual_seed(123)
    B, T, U, V = 4, 7, 4, 9
    K = len(durations)
    enc_lens = torch.tensor([7, 5, 1, 0], dtype=torch.long)
    tgt_lens = torch.tensor([4, 2, 0, 1], dtype=torch.long)
    targets = torch.tensor(
        [
            [1, 3, 2, 7],
            [4, 0, 5, 6],  # includes blank_id=0 edge case
            [2, 2, 2, 2],
            [3, 1, 1, 1],
        ],
        dtype=torch.long,
    )

    # Slice views mimicking JointNetwork.forward output (non-contiguous strides)
    raw1 = torch.randn(B, T, U + 1, V + K, dtype=torch.float64, requires_grad=True)
    raw2 = raw1.detach().clone().requires_grad_(True)

    loss_ref = _naive_tdt_loss(
        raw1[..., :V], raw1[..., V:], targets, enc_lens, tgt_lens,
        durations=durations, blank_id=0, fastemit_lambda=fastemit_lambda, reduction=reduction,
    )
    loss_new = tdt_loss_fp32(
        raw2[..., :V], raw2[..., V:], targets, enc_lens, tgt_lens,
        durations=durations, blank_id=0, fastemit_lambda=fastemit_lambda, reduction=reduction,
    )
    assert torch.allclose(loss_new, loss_ref, atol=1e-10, rtol=1e-10)

    grad_out = torch.linspace(0.5, 1.5, B, dtype=torch.float64) if reduction == "none" else torch.tensor(1.7, dtype=torch.float64)
    loss_ref.backward(grad_out)
    loss_new.backward(grad_out)
    assert torch.allclose(raw2.grad, raw1.grad, atol=1e-10, rtol=1e-10)


def test_tdt_analytic_empty_targets_and_all_zero_enc():
    torch.manual_seed(0)
    # Empty targets (U_max == 0)
    tok = torch.randn(2, 4, 1, 6, dtype=torch.float64, requires_grad=True)
    dur = torch.randn(2, 4, 1, 5, dtype=torch.float64, requires_grad=True)
    tok_r = tok.detach().clone().requires_grad_(True)
    dur_r = dur.detach().clone().requires_grad_(True)
    tgts = torch.zeros((2, 0), dtype=torch.long)
    enc_lens = torch.tensor([4, 1], dtype=torch.long)
    tgt_lens = torch.tensor([0, 0], dtype=torch.long)

    l_new = tdt_loss_fp32(tok, dur, tgts, enc_lens, tgt_lens, durations=(0, 1, 2, 3, 4))
    l_ref = _naive_tdt_loss(tok_r, dur_r, tgts, enc_lens, tgt_lens, durations=(0, 1, 2, 3, 4))
    assert torch.allclose(l_new, l_ref, atol=1e-10)
    l_new.backward()
    l_ref.backward()
    assert torch.allclose(tok.grad, tok_r.grad, atol=1e-10)
    assert torch.allclose(dur.grad, dur_r.grad, atol=1e-10)

    # All enc_lengths == 0
    tok_z = torch.randn(2, 3, 2, 5, dtype=torch.float32, requires_grad=True)
    dur_z = torch.randn(2, 3, 2, 5, dtype=torch.float32, requires_grad=True)
    l_z = tdt_loss_fp32(
        tok_z, dur_z, torch.ones((2, 1), dtype=torch.long),
        torch.tensor([0, 0]), torch.tensor([1, 0]),
    )
    assert l_z.item() == 0.0
    l_z.backward()
    assert torch.equal(tok_z.grad, torch.zeros_like(tok_z))
    assert torch.equal(dur_z.grad, torch.zeros_like(dur_z))


def test_tdt_analytic_gradcheck_float64():
    torch.manual_seed(7)
    tok = torch.randn(2, 4, 3, 5, dtype=torch.float64, requires_grad=True)
    dur = torch.randn(2, 4, 3, 4, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
    enc_lens = torch.tensor([4, 3], dtype=torch.long)
    tgt_lens = torch.tensor([2, 1], dtype=torch.long)
    assert torch.autograd.gradcheck(
        lambda t, d: _TDTLossAnalyticFn.apply(
            t, d, targets, enc_lens, tgt_lens, (0, 1, 2, 3), 0, 0.0, "mean"
        ),
        (tok, dur),
        eps=1e-6,
        atol=1e-4,
    )


def test_triton_kernels_importable():
    if _HAS_TRITON:
        for k in (_tdt_log_probs_kernel, _tdt_alpha_kernel, _tdt_backward_kernel, _tdt_tok_grad_kernel):
            assert k is not None


@pytest.mark.parametrize("stable_symmetric_erase", [False, True])
@pytest.mark.parametrize("seq_len", [1, 7, 16, 17, 35])
def test_gdn2_chunked_wy_matches_sequential_forward_and_backward(stable_symmetric_erase, seq_len):
    torch.manual_seed(99)
    B, H, Dk = 2, 2, 16
    dim = H * Dk

    m_seq = GatedDeltaNet2(
        hidden_dim=dim, num_heads=H, head_dim=Dk, g_rank=8,
        conv_kernel_size=4, stable_symmetric_erase=stable_symmetric_erase, chunk_size=1,
    )
    m_chk = GatedDeltaNet2(
        hidden_dim=dim, num_heads=H, head_dim=Dk, g_rank=8,
        conv_kernel_size=4, stable_symmetric_erase=stable_symmetric_erase, chunk_size=16,
    )
    m_chk.load_state_dict(m_seq.state_dict())

    x1 = torch.randn(B, seq_len, dim, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    s0_1 = m_seq.init_state(B, x1.device, x1.dtype)
    s0_2 = tuple(t.clone() for t in s0_1)
    # Use non-zero initial state to verify chunked carry propagation
    s0_1 = (*s0_1[:3], torch.randn_like(s0_1[3]) * 0.2)
    s0_2 = (*s0_2[:3], s0_1[3].detach().clone())

    y1, st1 = m_seq(x1, state=s0_1)
    y2, st2 = m_chk(x2, state=s0_2)

    assert torch.allclose(y2, y1, atol=1e-5, rtol=1e-4)
    assert torch.allclose(st2[3], st1[3], atol=1e-5, rtol=1e-4)

    g_y = torch.randn_like(y1)
    g_s = torch.randn_like(st1[3])
    (y1 * g_y).sum().add((st1[3] * g_s).sum()).backward()
    (y2 * g_y).sum().add((st2[3] * g_s).sum()).backward()

    assert torch.allclose(x2.grad, x1.grad, atol=1e-4, rtol=1e-3)
    for (n1, p1), (n2, p2) in zip(m_seq.named_parameters(), m_chk.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p2.grad, p1.grad, atol=1e-4, rtol=1e-3), f"grad mismatch in {n1}"


def test_gdn2_chunked_extreme_decay_is_stable():
    torch.manual_seed(3)
    m_seq = GatedDeltaNet2(hidden_dim=32, num_heads=2, head_dim=16, g_rank=8, chunk_size=1)
    m_chk = GatedDeltaNet2(hidden_dim=32, num_heads=2, head_dim=16, g_rank=8, chunk_size=16)
    with torch.no_grad():
        m_seq.A_log.fill_(5.0)
        m_seq.dt_bias.fill_(3.0)
    m_chk.load_state_dict(m_seq.state_dict())

    x1 = torch.randn(2, 25, 32, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1, s1 = m_seq(x1)
    y2, s2 = m_chk(x2)
    assert torch.isfinite(y2).all() and torch.isfinite(s2[3]).all()
    assert torch.allclose(y2, y1, atol=1e-5)
    y1.sum().backward()
    y2.sum().backward()
    assert torch.isfinite(x2.grad).all()
    assert torch.allclose(x2.grad, x1.grad, atol=1e-4)


def test_polar_express_cpu_and_capability_branch():
    g = torch.randn(16, 32)
    out = polar_express(g, steps=5)
    assert out.shape == g.shape and out.dtype == g.dtype and torch.isfinite(out).all()

    # Verify Turing (sm_75) picks float32 while Ampere+ (sm_80) picks bfloat16
    with (
        patch.object(torch.Tensor, "is_cuda", new=True),
        patch("torch.cuda.get_device_capability", return_value=(7, 5)),
        patch.object(torch.Tensor, "to", wraps=g.to) as spy_to,
    ):
        polar_express(g, steps=1)
        assert spy_to.call_args_list[0].kwargs.get("dtype") == torch.float32

    with (
        patch.object(torch.Tensor, "is_cuda", new=True),
        patch("torch.cuda.get_device_capability", return_value=(8, 0)),
        patch.object(torch.Tensor, "to", wraps=g.to) as spy_to,
    ):
        polar_express(g, steps=1)
        assert spy_to.call_args_list[0].kwargs.get("dtype") == torch.bfloat16
