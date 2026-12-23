"""Pure PyTorch fp32 Token-and-Duration Transducer (TDT) forward-backward loss.

Canonical lattice semantics (matching NeMo TDT / Xu et al. 2023 and exact RNN-T at durations=(0, 1)):
- Nodes: (t, u) for t in [0, T_b - 1], u in [0, U_b], plus absorbing TERMINAL.
- Label emission (u < U_b): (t, u) -> (t + d, u + 1) for all d in durations (incl. d = 0),
  valid iff t + d < T_b.
- Blank emission: d = 0 is strictly forbidden; blank duration log-probs are renormalized
  over d > 0. Transitions (t, u) -> (t + d, u) are valid iff t + d < T_b when u < U_b.
  When u == U_b, any blank transition with t + d >= T_b terminates at TERMINAL.
"""

from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F


def _logsumexp_pair(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.logaddexp(a, b)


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
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"Unsupported reduction={reduction!r}; expected 'mean', 'sum', or 'none'.")

    durs = tuple(int(d) for d in durations)
    num_durs = len(durs)
    if num_durs < 2 or durs[0] != 0 or any(d < 0 for d in durs):
        raise ValueError(f"Invalid durations={durs}; expected sorted ints starting with 0.")
    if duration_logits.shape[-1] != num_durs:
        raise ValueError(
            f"duration_logits last dim ({duration_logits.shape[-1]}) != len(durations) ({num_durs})"
        )

    batch_size, max_t, u_plus_1, vocab_size = token_logits.shape
    max_u = u_plus_1 - 1
    device = token_logits.device
    compute_dtype = torch.float64 if token_logits.dtype == torch.float64 else torch.float32
    device_type = device.type if device.type in ("cuda", "cpu") else "cpu"

    with torch.amp.autocast(device_type=device_type, enabled=False):
        tok_f = token_logits.to(dtype=compute_dtype)
        dur_f = duration_logits.to(dtype=compute_dtype)

        neg_inf = torch.tensor(float("-inf"), dtype=compute_dtype, device=device)
        zero = torch.tensor(0.0, dtype=compute_dtype, device=device)

        log_p_tok = F.log_softmax(tok_f, dim=-1)  # (B, T, U+1, V)
        log_p_dur = F.log_softmax(dur_f, dim=-1)  # (B, T, U+1, K)

        # Blank forbids d == 0; renormalize duration log-probs over d > 0
        dur_zero_mask = torch.tensor([d == 0 for d in durs], device=device, dtype=torch.bool)
        log_p_dur_blank = F.log_softmax(
            dur_f.masked_fill(dur_zero_mask.view(1, 1, 1, num_durs), neg_inf), dim=-1
        )

        # Clamp targets solely for safe gather on padded positions (masked out below)
        safe_targets = targets.clamp(min=0, max=vocab_size - 1)
        if max_u > 0:
            gather_idx = safe_targets.view(batch_size, 1, max_u, 1).expand(batch_size, max_t, max_u, 1)
            log_p_emit_tok = torch.gather(log_p_tok[:, :, :max_u, :], dim=-1, index=gather_idx).squeeze(-1)
            if fastemit_lambda > 0.0:
                log_p_emit_tok = log_p_emit_tok + float(fastemit_lambda)
        else:
            log_p_emit_tok = torch.empty((batch_size, max_t, 0), dtype=compute_dtype, device=device)

        log_p_blank_tok = log_p_tok[:, :, :, blank_id]  # (B, T, U+1)

        enc_lens = enc_lengths.to(device=device, dtype=torch.long)
        tgt_lens = target_lengths.to(device=device, dtype=torch.long)
        u_grid = torch.arange(u_plus_1, device=device, dtype=torch.long).unsqueeze(0)  # (1, U+1)
        valid_u_all = u_grid <= tgt_lens.unsqueeze(1)   # (B, U+1)
        valid_u_emit = u_grid[:, :max_u] < tgt_lens.unsqueeze(1) if max_u > 0 else None
        is_u_end = u_grid == tgt_lens.unsqueeze(1)      # (B, U+1)

        # Out-of-place table of row tensors alpha_rows[t]: (B, U+1)
        # Initialize strictly with -inf, setting alpha[0, 0] = 0 for samples with T_b > 0.
        alpha_rows: List[torch.Tensor] = [
            torch.full((batch_size, u_plus_1), float("-inf"), dtype=compute_dtype, device=device)
            for _ in range(max_t)
        ]
        if max_t > 0:
            init_row = torch.full((batch_size, u_plus_1), float("-inf"), dtype=compute_dtype, device=device)
            init_row = torch.where(
                (u_grid == 0) & (enc_lens.unsqueeze(1) > 0), zero, init_row
            )
            alpha_rows[0] = init_row

        terminal = torch.full((batch_size,), float("-inf"), dtype=compute_dtype, device=device)
        pos_dur_indices = [(k, d) for k, d in enumerate(durs) if d > 0]
        zero_dur_idx: Optional[int] = next((k for k, d in enumerate(durs) if d == 0), None)

        for t in range(max_t):
            t_valid = (t < enc_lens)  # (B,)
            if not bool(t_valid.any().item()):
                continue

            cur = alpha_rows[t]  # (B, U+1)

            # 1. Resolve d == 0 label transitions within the same frame t (out-of-place scan over u)
            if zero_dur_idx is not None and max_u > 0:
                lp_d0 = log_p_emit_tok[:, t, :] + log_p_dur[:, t, :max_u, zero_dur_idx]  # (B, U)
                cols: List[torch.Tensor] = [cur[:, 0]]
                for u in range(max_u):
                    can_emit = t_valid & valid_u_emit[:, u]
                    step_val = torch.where(can_emit, cols[u] + lp_d0[:, u], neg_inf)
                    next_col = _logsumexp_pair(cur[:, u + 1], step_val)
                    cols.append(next_col)
                cur = torch.stack(cols, dim=1)
                alpha_rows[t] = cur

            # 2. Propagate all positive durations d > 0 strictly forward to t + d (or TERMINAL)
            blank_tok_t = log_p_blank_tok[:, t, :]  # (B, U+1)
            for k, d in pos_dur_indices:
                t_next = t + d
                in_bounds = t_valid & (t_next < enc_lens)       # (B,)
                is_terminal = t_valid & (t_next >= enc_lens)    # (B,)

                # Blank emission: (t, u) -> (t + d, u)
                lp_blank_d = blank_tok_t + log_p_dur_blank[:, t, :, k]  # (B, U+1)
                if bool(in_bounds.any().item()) and t_next < max_t:
                    blank_contrib = torch.where(
                        in_bounds.unsqueeze(1) & valid_u_all,
                        cur + lp_blank_d,
                        neg_inf,
                    )
                    alpha_rows[t_next] = _logsumexp_pair(alpha_rows[t_next], blank_contrib)

                # Terminal blank at u == U_b when t + d >= T_b
                if bool(is_terminal.any().item()):
                    safe_u = tgt_lens.clamp(min=0, max=max_u)
                    cur_u_end = torch.gather(cur, dim=1, index=safe_u.unsqueeze(1)).squeeze(1)
                    lp_term = torch.gather(lp_blank_d, dim=1, index=safe_u.unsqueeze(1)).squeeze(1)
                    term_contrib = torch.where(is_terminal, cur_u_end + lp_term, neg_inf)
                    terminal = _logsumexp_pair(terminal, term_contrib)

                # Label emission: (t, u) -> (t + d, u + 1), valid iff u < U_b and t + d < T_b
                if max_u > 0 and bool(in_bounds.any().item()) and t_next < max_t:
                    lp_emit_d = log_p_emit_tok[:, t, :] + log_p_dur[:, t, :max_u, k]  # (B, U)
                    emit_contrib = torch.where(
                        in_bounds.unsqueeze(1) & valid_u_emit,
                        cur[:, :max_u] + lp_emit_d,
                        neg_inf,
                    )
                    padded_emit = torch.cat(
                        [
                            torch.full((batch_size, 1), float("-inf"), dtype=compute_dtype, device=device),
                            emit_contrib,
                        ],
                        dim=1,
                    )
                    alpha_rows[t_next] = _logsumexp_pair(alpha_rows[t_next], padded_emit)

        losses = -terminal
        # Samples with zero encoder length have no valid lattice nodes; yield 0 loss safely
        losses = torch.where(enc_lens > 0, losses, torch.zeros_like(losses))

        if reduction == "none":
            return losses
        if reduction == "sum":
            return losses.sum()
        valid_count = (enc_lens > 0).sum().clamp(min=1).to(dtype=compute_dtype)
        return losses.sum() / valid_count
