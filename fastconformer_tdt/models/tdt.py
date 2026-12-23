"""JointNetwork, FastConformerTDT model, chunked TDT loss, and bounded-state greedy TDT decoder."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from fastconformer_tdt.config import FastConformerTDTConfig
from fastconformer_tdt.models.conformer import FastConformerEncoder
from fastconformer_tdt.models.gdn2 import GDN2HybridPredictionNetwork
from fastconformer_tdt.models.tdt_loss import tdt_loss_fp32


@dataclass
class DecodeResult:
    """Greedy TDT decoding output for one utterance."""

    token_ids: List[int] = field(default_factory=list)
    frame_indices: List[int] = field(default_factory=list)
    timestamps_sec: List[float] = field(default_factory=list)
    durations_emitted: List[int] = field(default_factory=list)
    blank_count: int = 0
    emit_count: int = 0


class JointNetwork(nn.Module):
    """Parakeet-TDT style additive Joint Network outputting token + duration logits."""

    def __init__(
        self,
        enc_dim: int = 256,
        pred_dim: int = 256,
        joint_dim: int = 256,
        vocab_size: int = 1280,
        num_durations: int = 5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.num_durations = num_durations
        self.enc_proj = nn.Linear(enc_dim, joint_dim)
        self.pred_proj = nn.Linear(pred_dim, joint_dim)
        self.drop = nn.Dropout(dropout)
        self.joint_out = nn.Linear(joint_dim, vocab_size + num_durations)

    def forward(
        self,
        enc_out: torch.Tensor,
        pred_out: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute joint logits over (B, T, U+1)."""
        e = self.enc_proj(enc_out).unsqueeze(2)   # (B, T, 1, J)
        p = self.pred_proj(pred_out).unsqueeze(1) # (B, 1, U+1, J)
        h = self.drop(F.relu(e + p))
        logits = self.joint_out(h)
        return logits[..., : self.vocab_size], logits[..., self.vocab_size :]

    def forward_step(
        self,
        enc_step: torch.Tensor,
        pred_step: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute joint logits for a single (t, u) pair: enc_step (B, D), pred_step (B, D)."""
        h = self.drop(F.relu(self.enc_proj(enc_step) + self.pred_proj(pred_step)))
        logits = self.joint_out(h)
        return logits[..., : self.vocab_size], logits[..., self.vocab_size :]


class FastConformerTDT(nn.Module):
    """End-to-end non-causal FastConformer-TDT (~48.42M) with 3:1 GDN-2 prediction network."""

    def __init__(self, cfg: FastConformerTDTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = FastConformerEncoder(cfg)
        self.decoder = GDN2HybridPredictionNetwork(cfg)
        self.joint = JointNetwork(
            enc_dim=cfg.hidden_dim,
            pred_dim=cfg.pred_dim,
            joint_dim=cfg.joint_dim,
            vocab_size=cfg.vocab_size,
            num_durations=cfg.num_durations,
            dropout=cfg.joint_dropout,
        )

    def encode(
        self,
        features: torch.Tensor,
        feature_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        enc_out, enc_lens = self.encoder(features, lengths=feature_lengths)
        if enc_lens is None:
            enc_lens = torch.full(
                (features.shape[0],), enc_out.shape[1], device=features.device, dtype=torch.long
            )
        return enc_out, enc_lens

    def compute_loss(
        self,
        features: torch.Tensor,
        feature_lengths: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
        tdt_chunk_size: Optional[int] = None,
        reduction: str = "mean",
    ) -> Dict[str, torch.Tensor]:
        """Compute pure TDT loss with optional batch micro-chunking for 16 GB GPU safety."""
        batch_size = features.shape[0]
        enc_out, enc_lens = self.encode(features, feature_lengths)

        bos = torch.full(
            (batch_size, 1), self.cfg.blank_id, device=targets.device, dtype=targets.dtype
        )
        decoder_in = torch.cat([bos, targets], dim=1)  # (B, U_max + 1)
        pred_out = self.decoder(decoder_in, lengths=target_lengths + 1)

        if tdt_chunk_size is None or tdt_chunk_size <= 0 or batch_size <= tdt_chunk_size:
            tok_logits, dur_logits = self.joint(enc_out, pred_out)
            loss = tdt_loss_fp32(
                token_logits=tok_logits,
                duration_logits=dur_logits,
                targets=targets,
                enc_lengths=enc_lens,
                target_lengths=target_lengths,
                durations=self.cfg.durations,
                blank_id=self.cfg.blank_id,
                fastemit_lambda=self.cfg.fastemit_lambda,
                reduction=reduction,
            )
        else:
            chunk_losses: List[torch.Tensor] = []
            for start in range(0, batch_size, tdt_chunk_size):
                end = min(batch_size, start + tdt_chunk_size)
                c_enc_lens = enc_lens[start:end]
                c_tgt_lens = target_lengths[start:end]
                c_max_t = max(1, int(c_enc_lens.max().item())) if c_enc_lens.numel() > 0 else 1
                c_max_t = min(c_max_t, enc_out.shape[1])
                c_max_u = int(c_tgt_lens.max().item()) if c_tgt_lens.numel() > 0 else 0
                c_max_u = min(c_max_u, targets.shape[1])

                c_enc = enc_out[start:end, :c_max_t, :]
                c_pred = pred_out[start:end, : c_max_u + 1, :]
                c_tgt = targets[start:end, :c_max_u]

                c_tok, c_dur = self.joint(c_enc, c_pred)
                c_loss_sum = tdt_loss_fp32(
                    token_logits=c_tok,
                    duration_logits=c_dur,
                    targets=c_tgt,
                    enc_lengths=c_enc_lens,
                    target_lengths=c_tgt_lens,
                    durations=self.cfg.durations,
                    blank_id=self.cfg.blank_id,
                    fastemit_lambda=self.cfg.fastemit_lambda,
                    reduction="none" if reduction == "none" else "sum",
                )
                chunk_losses.append(c_loss_sum)

            if reduction == "none":
                loss = torch.cat(chunk_losses, dim=0)
            else:
                total_loss = torch.stack(chunk_losses).sum()
                if reduction == "sum":
                    loss = total_loss
                else:
                    valid_count = (enc_lens > 0).sum().clamp(min=1).to(dtype=total_loss.dtype)
                    loss = total_loss / valid_count

        return {"loss": loss, "tdt_loss": loss.detach()}

    @torch.no_grad()
    def greedy_decode(
        self,
        features: torch.Tensor,
        feature_lengths: torch.Tensor,
        max_symbols_per_step: Optional[int] = None,
    ) -> List[DecodeResult]:
        """Greedy autoregressive TDT decoding with bounded GDN-2 + KV states and loop guards."""
        if max_symbols_per_step is None:
            max_symbols_per_step = self.cfg.max_symbols_per_step

        enc_out, enc_lens = self.encode(features, feature_lengths)
        batch_size = features.shape[0]
        frame_sec = self.cfg.frame_duration_sec
        durations = self.cfg.durations
        blank_id = self.cfg.blank_id
        results: List[DecodeResult] = []

        for b in range(batch_size):
            t_len = int(enc_lens[b].item())
            res = DecodeResult()
            if t_len <= 0:
                results.append(res)
                continue

            state = self.decoder.init_state(1, device=enc_out.device, dtype=enc_out.dtype)
            bos = torch.tensor([blank_id], device=enc_out.device, dtype=torch.long)
            pred_vec, state = self.decoder.step(bos, state=state)

            t = 0
            symbols_on_frame = 0
            while t < t_len:
                enc_step = enc_out[b, t : t + 1, :]  # (1, D)
                tok_logits, dur_logits = self.joint.forward_step(enc_step, pred_vec)
                tok_id = int(tok_logits.argmax(dim=-1).item())
                dur_idx = int(dur_logits.argmax(dim=-1).item())
                dur_val = int(durations[dur_idx])
                res.durations_emitted.append(dur_val)

                if tok_id == blank_id:
                    res.blank_count += 1
                    t += max(1, dur_val)
                    symbols_on_frame = 0
                else:
                    res.emit_count += 1
                    res.token_ids.append(tok_id)
                    res.frame_indices.append(t)
                    res.timestamps_sec.append(round(t * frame_sec, 4))
                    tok_t = torch.tensor([tok_id], device=enc_out.device, dtype=torch.long)
                    pred_vec, state = self.decoder.step(tok_t, state=state)

                    if dur_val == 0:
                        symbols_on_frame += 1
                        if symbols_on_frame >= max_symbols_per_step:
                            t += 1
                            symbols_on_frame = 0
                    else:
                        t += dur_val
                        symbols_on_frame = 0

            results.append(res)
        return results
