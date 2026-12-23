"""Strictly causal 4-layer 3:1 Gated DeltaNet-2 (GDN-2) + Causal Token Attention Prediction Network."""

import math
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from fastconformer_tdt.config import FastConformerTDTConfig
from fastconformer_tdt.models.attention import CausalSlidingWindowAttention

# (conv_q, conv_k, conv_v, S_fp32)
GDN2State = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(dtype=x.dtype) * self.weight


class DecoderFFN(nn.Module):
    """Two-layer SiLU feedforward block for the prediction network."""

    def __init__(self, dim: int, ff_mult: int = 2, dropout: float = 0.0) -> None:
        super().__init__()
        inner = dim * ff_mult
        self.linear1 = nn.Linear(dim, inner, bias=True)
        self.linear2 = nn.Linear(inner, dim, bias=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.drop(F.silu(self.linear1(x))))


class GatedDeltaNet2(nn.Module):
    """Gated DeltaNet-2 (GDN-2) with decoupled channel-wise erase (b_t), write (w_t), and decay (D_t).

    Exact recurrence (executed strictly in fp32):
        S_t = (I - k_t (b_t * k_t)^T) Diag(alpha_t) S_{t-1} + k_t (w_t * v_t)^T
        y_t = S_t^T (q_t / sqrt(head_dim))

    Algebraic form without materializing (D_k, D_k):
        S <- S * alpha_t.unsqueeze(-1)
        mem = (erased_k @ S)
        S <- S + k_t.unsqueeze(-1) * (w_t * v_t - mem).unsqueeze(-2)
        y_t = q_t @ S

    When `stable_symmetric_erase=True`, `erased_k = sqrt(b_t) * k_t` and the erase outer product
    uses `erased_k` as well so `(I - erased_k @ erased_k^T)` has eigenvalues strictly in [0, 1].
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 4,
        head_dim: int = 64,
        g_rank: int = 64,
        conv_kernel_size: int = 4,
        stable_symmetric_erase: bool = False,
        eps: float = 1e-6,
        chunk_size: int = 16,
    ) -> None:
        super().__init__()
        if hidden_dim != num_heads * head_dim:
            raise ValueError(f"hidden_dim ({hidden_dim}) must equal num_heads * head_dim ({num_heads}*{head_dim})")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.g_rank = g_rank
        self.conv_kernel_size = conv_kernel_size
        self.stable_symmetric_erase = stable_symmetric_erase
        self.eps = eps
        self.chunk_size = max(1, int(chunk_size))

        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.b_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.g_a_proj = nn.Linear(hidden_dim, g_rank, bias=False)
        self.g_b_proj = nn.Linear(g_rank, hidden_dim, bias=True)
        # Mamba-2/FLA-style decay initialization: moderate-to-long retention
        self.A_log = nn.Parameter(torch.log(torch.empty(num_heads).uniform_(1.0, 8.0)))
        dt = torch.exp(torch.linspace(math.log(0.005), math.log(0.05), hidden_dim))
        inv_sp = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_sp)

        self.q_conv = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size=conv_kernel_size, groups=hidden_dim, bias=True
        )
        self.k_conv = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size=conv_kernel_size, groups=hidden_dim, bias=True
        )
        self.v_conv = nn.Conv1d(
            hidden_dim, hidden_dim, kernel_size=conv_kernel_size, groups=hidden_dim, bias=True
        )

        self.o_gate_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.o_norm = RMSNorm(head_dim, eps=eps)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> GDN2State:
        pad = max(0, self.conv_kernel_size - 1)
        conv_q = torch.zeros((batch_size, self.hidden_dim, pad), device=device, dtype=dtype)
        conv_k = torch.zeros((batch_size, self.hidden_dim, pad), device=device, dtype=dtype)
        conv_v = torch.zeros((batch_size, self.hidden_dim, pad), device=device, dtype=dtype)
        s_state = torch.zeros(
            (batch_size, self.num_heads, self.head_dim, self.head_dim),
            device=device,
            dtype=torch.float32,
        )
        return (conv_q, conv_k, conv_v, s_state)

    def _causal_short_conv(
        self,
        x: torch.Tensor,
        conv: nn.Conv1d,
        conv_cache: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L, D), conv_cache: (B, D, k-1)
        x_t = x.transpose(1, 2)
        pad = self.conv_kernel_size - 1
        buf = torch.cat([conv_cache.to(dtype=x_t.dtype), x_t], dim=2) if pad > 0 else x_t
        out = F.silu(conv(buf)).transpose(1, 2)
        new_cache = buf[:, :, -pad:].contiguous() if pad > 0 else conv_cache
        return out, new_cache

    def _run_sequence(
        self,
        x: torch.Tensor,
        state: Optional[GDN2State] = None,
    ) -> Tuple[torch.Tensor, GDN2State]:
        batch_size, seq_len, _ = x.shape
        if state is None:
            state = self.init_state(batch_size, device=x.device, dtype=x.dtype)
        conv_q_cache, conv_k_cache, conv_v_cache, s_init = state

        if seq_len == 0:
            return x, state

        # Parallel projections, short causal depthwise convolutions, and gating
        q, new_cq = self._causal_short_conv(self.q_proj(x), self.q_conv, conv_q_cache)
        k, new_ck = self._causal_short_conv(self.k_proj(x), self.k_conv, conv_k_cache)
        v, new_cv = self._causal_short_conv(self.v_proj(x), self.v_conv, conv_v_cache)

        b_gate = torch.sigmoid(self.b_proj(x))
        w_gate = torch.sigmoid(self.w_proj(x))
        g_raw = self.g_b_proj(self.g_a_proj(x))
        o_gate = F.silu(self.o_gate_proj(x))

        # Strictly fp32 recurrence for numerical stability under fp16/bf16 AMP
        device_type = x.device.type if x.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            q_f = q.float().view(batch_size, seq_len, self.num_heads, self.head_dim)
            k_f = k.float().view(batch_size, seq_len, self.num_heads, self.head_dim)
            v_f = v.float().view(batch_size, seq_len, self.num_heads, self.head_dim)
            b_f = b_gate.float().view(batch_size, seq_len, self.num_heads, self.head_dim)
            w_f = w_gate.float().view(batch_size, seq_len, self.num_heads, self.head_dim)

            q_f = F.normalize(q_f, p=2, dim=-1, eps=self.eps) * (self.head_dim ** -0.5)
            k_f = F.normalize(k_f, p=2, dim=-1, eps=self.eps)

            g_f = g_raw.float() + self.dt_bias.float().view(1, 1, -1)
            g_f = g_f.view(batch_size, seq_len, self.num_heads, self.head_dim)
            neg_a = -torch.exp(self.A_log.float().clamp(max=10.0)).view(1, 1, self.num_heads, 1)
            log_alpha = (neg_a * F.softplus(g_f)).clamp(min=-20.0, max=0.0)

            s = s_init.float()
            if seq_len == 1 or self.chunk_size <= 1:
                alpha_f = torch.exp(log_alpha)
                outputs = []
                for t in range(seq_len):
                    q_t = q_f[:, t]       # (B, H, D_k)
                    k_t = k_f[:, t]       # (B, H, D_k)
                    v_t = v_f[:, t]       # (B, H, D_v)
                    b_t = b_f[:, t]       # (B, H, D_k)
                    w_t = w_f[:, t]       # (B, H, D_v)
                    a_t = alpha_f[:, t]   # (B, H, D_k)

                    s = s * a_t.unsqueeze(-1)
                    if self.stable_symmetric_erase:
                        sqrt_b = torch.sqrt(b_t.clamp(min=0.0))
                        erased_k = sqrt_b * k_t
                        write_k_erase = erased_k
                    else:
                        erased_k = b_t * k_t
                        write_k_erase = k_t

                    mem = torch.matmul(erased_k.unsqueeze(-2), s).squeeze(-2)  # (B, H, D_v)
                    s = (
                        s
                        - torch.matmul(write_k_erase.unsqueeze(-1), mem.unsqueeze(-2))
                        + torch.matmul(k_t.unsqueeze(-1), (w_t * v_t).unsqueeze(-2))
                    )
                    y_t = torch.matmul(q_t.unsqueeze(-2), s).squeeze(-2)  # (B, H, D_v)
                    outputs.append(y_t)
                y = torch.stack(outputs, dim=1)  # (B, L, H, D_v)
                new_s = s
            else:
                y, new_s = self._chunked_wy_scan(q_f, k_f, v_f, b_f, w_f, log_alpha, s)

        y = self.o_norm(y.to(dtype=x.dtype)).view(batch_size, seq_len, self.hidden_dim)
        y = self.o_proj(y * o_gate)
        return y, (new_cq, new_ck, new_cv, new_s)

    def _chunked_wy_scan(
        self,
        q_f: torch.Tensor,
        k_f: torch.Tensor,
        v_f: torch.Tensor,
        b_f: torch.Tensor,
        w_f: torch.Tensor,
        log_alpha: torch.Tensor,
        s_init: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact chunked parallel WY representation of the GDN-2 recurrence (strictly fp32).

        Replaces the `O(L)` Python token loop with `ceil(L / C)` batched GEMMs and
        unit-lower-triangular solves, compatible with CPU, Turing T4 (sm_75), and newer GPUs.
        """
        batch_size, seq_len, num_heads, head_dim = q_f.shape
        c = min(self.chunk_size, seq_len)
        pad_len = (c - (seq_len % c)) % c
        device = q_f.device

        # Layout: (B, H, L, D)
        q_h = q_f.transpose(1, 2)
        k_h = k_f.transpose(1, 2)
        vt_h = (w_f * v_f).transpose(1, 2)
        if self.stable_symmetric_erase:
            e_h = (torch.sqrt(b_f.clamp(min=0.0)) * k_f).transpose(1, 2)
            u_h = e_h
        else:
            e_h = (b_f * k_f).transpose(1, 2)
            u_h = k_h
        la_h = log_alpha.transpose(1, 2)

        if pad_len > 0:
            # Zero vectors with log_alpha=0 (decay=1) leave S unchanged across padded positions
            q_h = F.pad(q_h, (0, 0, 0, pad_len))
            k_h = F.pad(k_h, (0, 0, 0, pad_len))
            vt_h = F.pad(vt_h, (0, 0, 0, pad_len))
            e_h = F.pad(e_h, (0, 0, 0, pad_len))
            u_h = F.pad(u_h, (0, 0, 0, pad_len))
            la_h = F.pad(la_h, (0, 0, 0, pad_len))

        num_chunks = (seq_len + pad_len) // c
        incl_mask = torch.tril(torch.ones((c, c), device=device, dtype=torch.float32)).view(1, 1, c, c, 1)
        strict_mask = torch.tril(torch.ones((c, c), device=device, dtype=torch.float32), diagonal=-1).view(1, 1, c, c, 1)
        eye_c = torch.eye(c, device=device, dtype=torch.float32).view(1, 1, c, c)

        s = s_init
        y_chunks: List[torch.Tensor] = []
        for idx in range(num_chunks):
            st = idx * c
            en = st + c
            q_c = q_h[:, :, st:en, :]       # (B, H, C, D_k)
            k_c = k_h[:, :, st:en, :]
            vt_c = vt_h[:, :, st:en, :]     # (B, H, C, D_v)
            e_c = e_h[:, :, st:en, :]
            u_c = u_h[:, :, st:en, :]
            la_c = la_h[:, :, st:en, :]     # (B, H, C, D_k)

            gamma = torch.cumsum(la_c, dim=2)  # (B, H, C, D_k), <= 0
            d_c = torch.exp(gamma.clamp(min=-80.0, max=0.0))
            end_decay = torch.exp((gamma[:, :, -1:, :] - gamma).clamp(min=-80.0, max=0.0))

            diff = gamma.unsqueeze(3) - gamma.unsqueeze(2)  # (B, H, C, C, D_k): i - j
            g_incl = torch.exp(diff.clamp(min=-80.0, max=0.0)) * incl_mask
            g_strict = g_incl * strict_mask

            a_wk = torch.einsum("bhid,bhijd,bhjd->bhij", e_c, g_strict, k_c)
            a_we = torch.einsum("bhid,bhijd,bhjd->bhij", e_c, g_strict, u_c)
            a_qk = torch.einsum("bhid,bhijd,bhjd->bhij", q_c, g_incl, k_c)
            a_qe = torch.einsum("bhid,bhijd,bhjd->bhij", q_c, g_incl, u_c)

            rhs = torch.matmul(e_c * d_c, s) + torch.matmul(a_wk, vt_c)
            mem = torch.linalg.solve_triangular(eye_c + a_we, rhs, upper=False, unitriangular=True)

            y_c = torch.matmul(q_c * d_c, s) + torch.matmul(a_qk, vt_c) - torch.matmul(a_qe, mem)
            y_chunks.append(y_c)

            s = (
                s * d_c[:, :, -1:, :].transpose(-1, -2)
                + torch.matmul((k_c * end_decay).transpose(-1, -2), vt_c)
                - torch.matmul((u_c * end_decay).transpose(-1, -2), mem)
            )

        y_h = torch.cat(y_chunks, dim=2)[:, :, :seq_len, :]  # (B, H, L, D_v)
        return y_h.transpose(1, 2).contiguous(), s

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[GDN2State] = None,
    ) -> Tuple[torch.Tensor, GDN2State]:
        return self._run_sequence(x, state=state)

    def step(
        self,
        x_step: torch.Tensor,
        state: Optional[GDN2State] = None,
    ) -> Tuple[torch.Tensor, GDN2State]:
        if x_step.shape[1] != 1:
            raise ValueError(f"GatedDeltaNet2.step expects seq_len=1, got {x_step.shape[1]}")
        return self._run_sequence(x_step, state=state)


class HybridDecoderBlock(nn.Module):
    """Pre-RMSNorm residual decoder block wrapping either GDN-2 or Causal Token Attention + FFN."""

    def __init__(self, cfg: FastConformerTDTConfig, use_attention: bool = False) -> None:
        super().__init__()
        self.use_attention = use_attention
        self.norm1 = RMSNorm(cfg.pred_dim)
        if use_attention:
            self.mixer: nn.Module = CausalSlidingWindowAttention(
                hidden_dim=cfg.pred_dim,
                num_heads=cfg.pred_num_heads,
                head_dim=cfg.pred_head_dim,
                window_size=cfg.pred_attn_window_size,
                dropout=cfg.block_dropout,
            )
        else:
            self.mixer = GatedDeltaNet2(
                hidden_dim=cfg.pred_dim,
                num_heads=cfg.pred_num_heads,
                head_dim=cfg.pred_head_dim,
                g_rank=cfg.gdn_g_rank,
                conv_kernel_size=cfg.gdn_conv_kernel_size,
                stable_symmetric_erase=cfg.stable_symmetric_erase,
            )
        self.drop1 = nn.Dropout(cfg.block_dropout)
        self.norm2 = RMSNorm(cfg.pred_dim)
        self.ffn = DecoderFFN(
            dim=cfg.pred_dim,
            ff_mult=cfg.pred_ff_mult,
            dropout=cfg.ffn_hidden_dropout,
        )
        self.drop2 = nn.Dropout(cfg.block_dropout)

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.use_attention:
            m_out = self.mixer(self.norm1(x), lengths=lengths)
        else:
            m_out, _ = self.mixer(self.norm1(x), state=None)
        x = x + self.drop1(m_out)
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x

    def step(
        self,
        x_step: torch.Tensor,
        state: Any = None,
    ) -> Tuple[torch.Tensor, Any]:
        if self.use_attention:
            m_out, new_state = self.mixer.step(self.norm1(x_step), kv_cache=state)
        else:
            m_out, new_state = self.mixer.step(self.norm1(x_step), state=state)
        x = x_step + self.drop1(m_out)
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x, new_state


class GDN2HybridPredictionNetwork(nn.Module):
    """Strictly causal 4-layer 3:1 Prediction Network: [GDN-2, GDN-2, GDN-2, TokenAttn]."""

    def __init__(self, cfg: FastConformerTDTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.pred_dim)
        self.layers = nn.ModuleList(
            [
                HybridDecoderBlock(cfg, use_attention=((idx + 1) % 4 == 0))
                for idx in range(cfg.pred_num_layers)
            ]
        )
        self.norm_out = RMSNorm(cfg.pred_dim)

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> List[Any]:
        states: List[Any] = []
        for layer in self.layers:
            if layer.use_attention:
                states.append(None)
            else:
                states.append(layer.mixer.init_state(batch_size, device=device, dtype=dtype))
        return states

    def forward(
        self,
        tokens: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode token sequence (B, U+1) starting with BOS/<blank>=0 -> (B, U+1, pred_dim)."""
        x = self.token_embedding(tokens)
        for layer in self.layers:
            x = layer(x, lengths=lengths)
        return self.norm_out(x)

    def step(
        self,
        token_ids: torch.Tensor,
        state: Optional[List[Any]] = None,
    ) -> Tuple[torch.Tensor, List[Any]]:
        """Process one token ID per batch item (B,) -> ((B, pred_dim), new_state)."""
        batch_size = token_ids.shape[0]
        x = self.token_embedding(token_ids).unsqueeze(1)  # (B, 1, D)
        if state is None:
            state = self.init_state(batch_size, device=x.device, dtype=x.dtype)
        new_states: List[Any] = []
        for layer, layer_state in zip(self.layers, state):
            x, new_ls = layer.step(x, state=layer_state)
            new_states.append(new_ls)
        out = self.norm_out(x).squeeze(1)
        return out, new_states
