"""Non-causal 24L decoupled FastConformer encoder with 2-layer stride-2 subsampling (8x total)."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from fastconformer_tdt.config import FastConformerTDTConfig
from fastconformer_tdt.models.attention import ChunkedBlockSelfAttention


class Swish(nn.Module):
    """SiLU / Swish activation wrapper."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x)


class ConformerFeedForward(nn.Module):
    """Macaron-style Conformer feedforward module (pre-LayerNorm lives on parent block)."""

    def __init__(
        self,
        hidden_dim: int,
        ff_mult: int = 4,
        hidden_dropout: float = 0.1,
        output_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        inner_dim = hidden_dim * ff_mult
        self.linear1 = nn.Linear(hidden_dim, inner_dim)
        self.act = Swish()
        self.drop1 = nn.Dropout(hidden_dropout)
        self.linear2 = nn.Linear(inner_dim, hidden_dim)
        self.drop2 = nn.Dropout(output_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.linear2(x)
        return self.drop2(x)


class ConformerConvModule(nn.Module):
    """Non-causal Conformer convolution module using Linear layers instead of 1x1 Conv1d."""

    def __init__(
        self,
        hidden_dim: int,
        kernel_size: int = 9,
        expansion_factor: int = 2,
        stride: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert kernel_size % 2 == 1
        inner_dim = hidden_dim * expansion_factor
        self.kernel_size = kernel_size
        self.stride = stride
        padding = (kernel_size - 1) // 2

        self.pointwise_lin1 = nn.Linear(hidden_dim, inner_dim * 2)
        self.glu = nn.GLU(dim=-1)
        self.depthwise_conv = nn.Conv1d(
            in_channels=inner_dim,
            out_channels=inner_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=inner_dim,
        )
        self.norm = nn.BatchNorm1d(inner_dim)
        self.act = Swish()
        self.pointwise_lin2 = nn.Linear(inner_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def _compute_new_lengths(
        self,
        lengths: Optional[torch.Tensor],
        max_out_len: int,
    ) -> Optional[torch.Tensor]:
        if lengths is None:
            return None
        if self.stride <= 1:
            return lengths.clamp(max=max_out_len)
        new_lengths = torch.div(lengths + 1, self.stride, rounding_mode="floor").clamp(min=1)
        new_lengths = torch.where(lengths > 0, new_lengths, torch.zeros_like(lengths))
        return new_lengths.clamp(max=max_out_len)

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch_size, seq_len, _ = x.shape
        if seq_len == 0:
            new_lengths = (
                torch.zeros_like(lengths) if lengths is not None else None
            )
            return torch.zeros((batch_size, 0, self.pointwise_lin2.out_features), device=x.device, dtype=x.dtype), new_lengths

        x = self.pointwise_lin1(x)
        x = self.glu(x)

        if lengths is not None:
            valid = (
                torch.arange(seq_len, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
            ).unsqueeze(-1)
            x = x * valid.to(x.dtype)

        x_t = x.transpose(1, 2)
        x_t = self.depthwise_conv(x_t)
        x_t = self.norm(x_t)
        x_t = self.act(x_t)
        x = x_t.transpose(1, 2)
        x = self.dropout(self.pointwise_lin2(x))

        new_lengths = self._compute_new_lengths(lengths, max_out_len=x.shape[1])
        if new_lengths is not None:
            valid_out = (
                torch.arange(x.shape[1], device=x.device).unsqueeze(0) < new_lengths.unsqueeze(1)
            ).unsqueeze(-1)
            x = x * valid_out.to(x.dtype)
        return x, new_lengths


class ConformerBlock(nn.Module):
    """Non-causal Macaron Conformer block with optional stride-2 subsampling inside conv."""

    def __init__(self, cfg: FastConformerTDTConfig, subsample: bool = False) -> None:
        super().__init__()
        self.subsample = subsample
        stride = 2 if subsample else 1

        self.norm_feed_forward1 = nn.LayerNorm(cfg.hidden_dim)
        self.feed_forward1 = ConformerFeedForward(
            cfg.hidden_dim,
            ff_mult=cfg.ff_mult,
            hidden_dropout=cfg.ffn_hidden_dropout,
            output_dropout=cfg.block_dropout,
        )
        self.norm_self_att = nn.LayerNorm(cfg.hidden_dim)
        self.self_attn = ChunkedBlockSelfAttention(
            hidden_dim=cfg.hidden_dim,
            num_heads=cfg.num_heads,
            head_dim=cfg.head_dim,
            block_size=cfg.attention_block_size,
            dropout=cfg.block_dropout,
            max_pos_emb=cfg.max_position_embeddings,
        )
        self.norm_conv = nn.LayerNorm(cfg.hidden_dim)
        self.conv = ConformerConvModule(
            hidden_dim=cfg.hidden_dim,
            kernel_size=cfg.conv_kernel_size,
            expansion_factor=cfg.conv_expansion_factor,
            stride=stride,
            dropout=cfg.block_dropout,
        )
        self.norm_feed_forward2 = nn.LayerNorm(cfg.hidden_dim)
        self.feed_forward2 = ConformerFeedForward(
            cfg.hidden_dim,
            ff_mult=cfg.ff_mult,
            hidden_dropout=cfg.ffn_hidden_dropout,
            output_dropout=cfg.block_dropout,
        )
        self.norm_out = nn.LayerNorm(cfg.hidden_dim)

    def _pool_residual(self, x: torch.Tensor, target_len: int) -> torch.Tensor:
        """Average pool every 2 consecutive residual attention frames to match stride-2 conv output."""
        if x.shape[1] == 0 or target_len == 0:
            return torch.zeros((x.shape[0], target_len, x.shape[2]), device=x.device, dtype=x.dtype)
        if x.shape[1] % 2 == 1:
            x = F.pad(x, (0, 0, 0, 1))
        pooled = F.avg_pool1d(x.transpose(1, 2), kernel_size=2, stride=2).transpose(1, 2)
        if pooled.shape[1] > target_len:
            pooled = pooled[:, :target_len, :]
        elif pooled.shape[1] < target_len:
            pooled = F.pad(pooled, (0, 0, 0, target_len - pooled.shape[1]))
        return pooled

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), lengths=lengths)

        conv_out, new_lengths = self.conv(self.norm_conv(x), lengths=lengths)
        if self.subsample:
            res_in = x
            if lengths is not None:
                valid = (
                    torch.arange(res_in.shape[1], device=res_in.device).unsqueeze(0)
                    < lengths.unsqueeze(1)
                ).unsqueeze(-1)
                res_in = res_in * valid.to(res_in.dtype)
            x = self._pool_residual(res_in, target_len=conv_out.shape[1]) + conv_out
        else:
            x = x + conv_out

        x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        x = self.norm_out(x)
        if new_lengths is not None and x.shape[1] > 0:
            valid_out = (
                torch.arange(x.shape[1], device=x.device).unsqueeze(0) < new_lengths.unsqueeze(1)
            ).unsqueeze(-1)
            x = x * valid_out.to(x.dtype)
        return x, new_lengths


class FastConformerEncoder(nn.Module):
    """Non-causal 24-layer FastConformer encoder (no CTC head; pure encoder output)."""

    def __init__(self, cfg: FastConformerTDTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.input_linear = nn.Linear(cfg.input_dim, cfg.hidden_dim)
        self.layers = nn.ModuleList(
            [
                ConformerBlock(cfg, subsample=(idx in cfg.subsampling_layers))
                for idx in range(cfg.num_layers)
            ]
        )
        self.dropout = nn.Dropout(cfg.output_dropout)

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.input_linear(x)
        cur_lengths = lengths
        if cur_lengths is not None and x.shape[1] > 0:
            valid = (
                torch.arange(x.shape[1], device=x.device).unsqueeze(0) < cur_lengths.unsqueeze(1)
            ).unsqueeze(-1)
            x = x * valid.to(x.dtype)
        for layer in self.layers:
            x, cur_lengths = layer(x, lengths=cur_lengths)
        x = self.dropout(x)
        if cur_lengths is not None and x.shape[1] > 0:
            valid = (
                torch.arange(x.shape[1], device=x.device).unsqueeze(0) < cur_lengths.unsqueeze(1)
            ).unsqueeze(-1)
            x = x * valid.to(x.dtype)
        return x, cur_lengths
