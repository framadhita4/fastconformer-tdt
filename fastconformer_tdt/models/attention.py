"""Non-causal decoupled chunked self-attention and causal sliding-window token attention.

Both modules use Shaw's relative positional embeddings, producing a 4D float attention bias
that dispatches PyTorch's `SDPBackend.EFFICIENT_ATTENTION` on CUDA (with `MATH` fallback)
and `SDPBackend.MATH` on CPU.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def _efficient_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run SDPA using EFFICIENT_ATTENTION on CUDA (fallback MATH) and MATH on CPU."""
    if q.is_cuda:
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            return F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
            )
    with sdpa_kernel(SDPBackend.MATH):
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
        )


class ChunkedBlockSelfAttention(nn.Module):
    """Non-causal block-diagonal self-attention with decoupled attention dim and Shaw's rel_pos.

    Supports decoupled `attn_dim = num_heads * head_dim != hidden_dim` (e.g., `hidden_dim=256`,
    `num_heads=6`, `head_dim=64`, `attn_dim=384`) for optimal `EFFICIENT_ATTENTION` alignment.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 6,
        head_dim: int = 64,
        block_size: int = 128,
        dropout: float = 0.1,
        max_pos_emb: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.attn_dim = num_heads * head_dim
        self.block_size = block_size
        self.max_pos_emb = max(1, max_pos_emb if max_pos_emb is not None else (block_size - 1))

        self.q_proj = nn.Linear(hidden_dim, self.attn_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, self.attn_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, self.attn_dim, bias=False)
        self.o_proj = nn.Linear(self.attn_dim, hidden_dim, bias=True)
        self.out_drop = nn.Dropout(dropout)

        self.rel_pos_emb = nn.Embedding(2 * self.max_pos_emb + 1, head_dim)
        pos = torch.arange(block_size, dtype=torch.long)
        rel_dist = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(
            -self.max_pos_emb, self.max_pos_emb
        ) + self.max_pos_emb
        self.register_buffer("rel_dist_idx", rel_dist, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply chunked block-diagonal self-attention over (B, T, hidden_dim) inputs."""
        batch_size, seq_len, dim = x.shape
        if seq_len == 0:
            return x

        block_size = self.block_size
        device = x.device
        x_in = x

        if lengths is None:
            valid_mask = torch.ones((batch_size, seq_len), device=device, dtype=torch.bool)
        else:
            valid_mask = torch.arange(seq_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)

        rem = seq_len % block_size
        pad_len = (block_size - rem) if rem != 0 else 0
        if pad_len > 0:
            x_in = F.pad(x_in, (0, 0, 0, pad_len))
            valid_mask = F.pad(valid_mask, (0, pad_len), value=False)

        padded_len = seq_len + pad_len
        num_blocks = padded_len // block_size
        num_chunks = batch_size * num_blocks

        x_blocks = x_in.reshape(num_chunks, block_size, dim)
        mask_blocks = valid_mask.reshape(num_chunks, block_size)
        block_lens = mask_blocks.sum(dim=-1)
        non_empty = block_lens > 0

        if not non_empty.any():
            return torch.zeros((batch_size, seq_len, dim), device=device, dtype=x.dtype)

        all_non_empty = bool(non_empty.all().item())
        if all_non_empty:
            x_active = x_blocks
            active_mask = mask_blocks
            active_lens = block_lens
        else:
            active_idx = non_empty.nonzero(as_tuple=True)[0]
            x_active = x_blocks[active_idx]
            active_mask = mask_blocks[active_idx]
            active_lens = block_lens[active_idx]

        n_active = x_active.shape[0]
        q = (
            self.q_proj(x_active)
            .view(n_active, block_size, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        k = (
            self.k_proj(x_active)
            .view(n_active, block_size, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        v = (
            self.v_proj(x_active)
            .view(n_active, block_size, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )

        # Shaw's relative positional attention bias: (n_active, num_heads, block_size, block_size)
        rel_emb = self.rel_pos_emb(self.rel_dist_idx).to(dtype=q.dtype)
        q_perm = q.permute(2, 0, 1, 3).reshape(block_size, n_active * self.num_heads, self.head_dim)
        pos_attn = torch.bmm(q_perm, rel_emb.transpose(1, 2))
        attn_bias = (
            pos_attn.view(block_size, n_active, self.num_heads, block_size).permute(1, 2, 0, 3)
            * (self.head_dim ** -0.5)
        ).contiguous()

        if (active_lens < block_size).any():
            neg_inf = torch.finfo(attn_bias.dtype).min
            key_mask = ~active_mask.unsqueeze(1).unsqueeze(2)
            attn_bias = attn_bias.masked_fill(key_mask, neg_inf)

        attn_heads = _efficient_sdpa(q, k, v, attn_mask=attn_bias)
        attn_active = attn_heads.transpose(1, 2).contiguous().view(n_active, block_size, self.attn_dim)

        active_mask_f = active_mask.unsqueeze(-1).to(attn_active.dtype)
        attn_active = attn_active * active_mask_f
        attn_active = self.out_drop(self.o_proj(attn_active))
        attn_active = attn_active * active_mask_f

        if all_non_empty:
            attn_out = attn_active
        else:
            attn_out = torch.zeros((num_chunks, block_size, dim), device=device, dtype=attn_active.dtype)
            attn_out[active_idx] = attn_active

        return attn_out.reshape(batch_size, padded_len, dim)[:, :seq_len, :]


class CausalSlidingWindowAttention(nn.Module):
    """Strictly causal sliding-window multi-head self-attention with Shaw's rel_pos and KV cache."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        head_dim: int = 64,
        window_size: int = 64,
        dropout: float = 0.1,
        max_pos_emb: Optional[int] = None,
    ) -> None:
        super().__init__()
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.attn_dim = num_heads * head_dim
        self.window_size = window_size
        self.max_pos_emb = max(1, max_pos_emb if max_pos_emb is not None else (window_size - 1))

        self.q_proj = nn.Linear(hidden_dim, self.attn_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, self.attn_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, self.attn_dim, bias=False)
        self.o_proj = nn.Linear(self.attn_dim, hidden_dim, bias=True)
        self.out_drop = nn.Dropout(dropout)

        self.rel_pos_emb = nn.Embedding(2 * self.max_pos_emb + 1, head_dim)

    def _compute_shaw_bias(self, q: torch.Tensor, rel_dist: torch.Tensor) -> torch.Tensor:
        """Compute Shaw relative bias (B, H, T_q, T_k) without materializing (T_q, T_k, D)."""
        batch_size, num_heads, q_len, _ = q.shape
        k_len = rel_dist.shape[1]
        q_rel = torch.matmul(q, self.rel_pos_emb.weight.to(dtype=q.dtype).t())
        idx = rel_dist.view(1, 1, q_len, k_len).expand(batch_size, num_heads, q_len, k_len)
        return (torch.gather(q_rel, dim=-1, index=idx) * (self.head_dim ** -0.5)).contiguous()

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply strictly causal sliding-window self-attention over (B, U, hidden_dim)."""
        batch_size, seq_len, dim = x.shape
        if seq_len == 0:
            return x
        device = x.device

        if lengths is None:
            valid_mask = torch.ones((batch_size, seq_len), device=device, dtype=torch.bool)
        else:
            valid_mask = torch.arange(seq_len, device=device).unsqueeze(0) < lengths.unsqueeze(1)

        if not valid_mask.any():
            return torch.zeros((batch_size, seq_len, dim), device=device, dtype=x.dtype)

        q = (
            self.q_proj(x)
            .view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        k = (
            self.k_proj(x)
            .view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        v = (
            self.v_proj(x)
            .view(batch_size, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )

        pos = torch.arange(seq_len, device=device, dtype=torch.long)
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # i - j
        rel_dist = diff.clamp(-self.max_pos_emb, self.max_pos_emb) + self.max_pos_emb
        attn_bias = self._compute_shaw_bias(q, rel_dist)

        # Causal + sliding window: 0 <= i - j < window_size
        allowed = (diff >= 0) & (diff < self.window_size)
        allowed = allowed.view(1, 1, seq_len, seq_len) & valid_mask.view(batch_size, 1, 1, seq_len)

        # Ensure invalid query rows have self-diagonal unmasked to avoid softmax(-inf) NaNs
        if (lengths is not None) and (not valid_mask.all()):
            self_diag = torch.eye(seq_len, device=device, dtype=torch.bool).unsqueeze(0)
            invalid_q = (~valid_mask).unsqueeze(-1)
            allowed = allowed | (self_diag & invalid_q).unsqueeze(1)

        neg_inf = torch.finfo(attn_bias.dtype).min
        attn_bias = attn_bias.masked_fill(~allowed, neg_inf).contiguous()

        attn_heads = _efficient_sdpa(q, k, v, attn_mask=attn_bias)
        attn_out = attn_heads.transpose(1, 2).contiguous().view(batch_size, seq_len, self.attn_dim)

        valid_f = valid_mask.unsqueeze(-1).to(attn_out.dtype)
        attn_out = attn_out * valid_f
        attn_out = self.out_drop(self.o_proj(attn_out))
        return attn_out * valid_f

    def step(
        self,
        x_step: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Process one token step (B, 1, D) with bounded rolling KV cache (<= window_size - 1)."""
        batch_size, step_len, _ = x_step.shape
        if step_len != 1:
            raise ValueError(f"CausalSlidingWindowAttention.step expects seq_len=1, got {step_len}")
        device = x_step.device

        q = (
            self.q_proj(x_step)
            .view(batch_size, 1, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        k_new = (
            self.k_proj(x_step)
            .view(batch_size, 1, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )
        v_new = (
            self.v_proj(x_step)
            .view(batch_size, 1, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )

        if kv_cache is None:
            k_all, v_all = k_new, v_new
        else:
            k_past, v_past = kv_cache
            k_all = torch.cat([k_past, k_new], dim=2).contiguous()
            v_all = torch.cat([v_past, v_new], dim=2).contiguous()

        # Trim to window_size so current query sees at most window_size-1 past + itself
        if k_all.shape[2] > self.window_size:
            k_all = k_all[:, :, -self.window_size :, :].contiguous()
            v_all = v_all[:, :, -self.window_size :, :].contiguous()

        k_len = k_all.shape[2]
        # Relative distances from current query (index k_len - 1) to keys 0..k_len-1
        rel_vals = torch.arange(k_len - 1, -1, -1, device=device, dtype=torch.long)
        rel_dist = (rel_vals.clamp(-self.max_pos_emb, self.max_pos_emb) + self.max_pos_emb).unsqueeze(0)
        attn_bias = self._compute_shaw_bias(q, rel_dist)

        attn_heads = _efficient_sdpa(q, k_all, v_all, attn_mask=attn_bias)
        attn_out = attn_heads.transpose(1, 2).contiguous().view(batch_size, 1, self.attn_dim)
        attn_out = self.out_drop(self.o_proj(attn_out))

        max_cache = self.window_size - 1
        if max_cache == 0:
            empty_k = k_all[:, :, :0, :].contiguous()
            empty_v = v_all[:, :, :0, :].contiguous()
            new_cache = (empty_k, empty_v)
        elif k_all.shape[2] > max_cache:
            new_cache = (k_all[:, :, -max_cache:, :].contiguous(), v_all[:, :, -max_cache:, :].contiguous())
        else:
            new_cache = (k_all, v_all)

        return attn_out, new_cache
