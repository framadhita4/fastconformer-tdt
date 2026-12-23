"""Acoustic feature extraction (80 log-Mels + 80 deltas, stacked 2x)."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from fastconformer_tdt.augmentation.spec_augment import SpecAugment


def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def create_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 400,
    n_mels: int = 80,
    f_min: float = 0.0,
    f_max: Optional[float] = None,
) -> torch.Tensor:
    """Create a Slaney-style triangular Mel filterbank matrix of shape (n_fft // 2 + 1, n_mels)."""
    if f_max is None:
        f_max = float(sample_rate) / 2.0

    n_freqs = n_fft // 2 + 1
    fft_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)

    mel_min = _hz_to_mel(torch.tensor(f_min))
    mel_max = _hz_to_mel(torch.tensor(f_max))
    mel_pts = torch.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)

    f_diff = hz_pts[1:] - hz_pts[:-1]
    slopes = hz_pts.unsqueeze(0) - fft_freqs.unsqueeze(1)

    down_slopes = (-slopes[:, :-2]) / f_diff[:-1].unsqueeze(0).clamp(min=1e-12)
    up_slopes = slopes[:, 2:] / f_diff[1:].unsqueeze(0).clamp(min=1e-12)
    fb = torch.maximum(torch.zeros(1), torch.minimum(down_slopes, up_slopes))

    enorm = 2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels]).clamp(min=1e-12)
    return fb * enorm.unsqueeze(0)


def compute_deltas(
    spec: torch.Tensor,
    win_length: int = 3,
    causal: bool = False,
) -> torch.Tensor:
    """Compute first-order delta features along the time dimension for (B, T, F) tensors."""
    assert win_length >= 3 and win_length % 2 == 1
    x = spec.transpose(1, 2)
    feat_dim = x.shape[1]

    if causal:
        # Causal OLS slope over the past `win_length` frames [t-(W-1), ..., t] (zero future lookahead).
        mu = (win_length - 1) / 2.0
        centered = torch.arange(win_length, device=spec.device, dtype=spec.dtype) - mu
        denom = float((centered * centered).sum().item())
        kernel_weights = (centered / denom).view(1, 1, win_length)
        padded = F.pad(x, (win_length - 1, 0), mode="replicate")
    else:
        n = (win_length - 1) // 2
        denom = 2.0 * sum(i * i for i in range(1, n + 1))
        kernel_weights = (
            torch.arange(-n, n + 1, device=spec.device, dtype=spec.dtype) / denom
        ).view(1, 1, win_length)
        padded = F.pad(x, (n, n), mode="replicate")

    kernel = kernel_weights.expand(feat_dim, 1, win_length)
    deltas = F.conv1d(padded, kernel, groups=feat_dim)
    return deltas.transpose(1, 2)


class AcousticFrontend(nn.Module):
    """Pure PyTorch acoustic frontend: 80 log-Mels + 80 deltas -> 2x frame stacking (320-dim, 50 Hz)."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        n_fft: int = 512,
        win_length: int = 400,
        hop_length: int = 160,
        frame_stack: int = 2,
        spec_augment: Optional[SpecAugment] = None,
        delta_win_length: int = 3,
        logmel_floor_db: Optional[float] = 8.0,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.frame_stack = frame_stack
        self.spec_augment = spec_augment
        self.delta_win_length = delta_win_length
        self.logmel_floor_db = logmel_floor_db
        self.causal = causal

        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        self.register_buffer(
            "mel_fb",
            create_mel_filterbank(sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels),
            persistent=False,
        )

    def extract_log_mel_and_delta(
        self,
        waveforms: torch.Tensor,
        waveform_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute normalized 80-dim log-Mel and 80-dim delta features at 100 Hz."""
        with torch.amp.autocast(device_type=waveforms.device.type, enabled=False):
            wav = waveforms.float()
            if self.causal:
                # Left-pad by (n_fft - 1) so frame t depends strictly on wav[0 .. t * hop_length] (zero lookahead).
                left_pad = max(0, self.n_fft - 1)
                wav_in = F.pad(wav, (left_pad, 0))
                stft = torch.stft(
                    wav_in,
                    n_fft=self.n_fft,
                    hop_length=self.hop_length,
                    win_length=self.win_length,
                    window=self.window.to(device=wav.device, dtype=wav.dtype),
                    center=False,
                    return_complex=True,
                )
                if waveform_lengths is not None:
                    feat_lengths = torch.where(
                        waveform_lengths > 0,
                        torch.div(waveform_lengths - 1, self.hop_length, rounding_mode="floor") + 1,
                        torch.zeros_like(waveform_lengths),
                    ).clamp(max=stft.shape[-1])
                else:
                    feat_lengths = torch.full(
                        (wav.shape[0],), stft.shape[-1], device=wav.device, dtype=torch.long
                    )
            else:
                stft = torch.stft(
                    wav,
                    n_fft=self.n_fft,
                    hop_length=self.hop_length,
                    win_length=self.win_length,
                    window=self.window.to(device=wav.device, dtype=wav.dtype),
                    center=True,
                    return_complex=True,
                )
                if waveform_lengths is not None:
                    feat_lengths = torch.div(waveform_lengths, self.hop_length, rounding_mode="floor") + 1
                    feat_lengths = feat_lengths.clamp(max=stft.shape[-1])
                else:
                    feat_lengths = torch.full(
                        (wav.shape[0],), stft.shape[-1], device=wav.device, dtype=torch.long
                    )

            power_spec = stft.abs().pow(2.0).transpose(1, 2)
            mel_spec = torch.matmul(power_spec, self.mel_fb.to(device=wav.device, dtype=wav.dtype))
            log_mel = torch.log10(mel_spec.clamp(min=1e-10))

            max_t = log_mel.shape[1]
            valid_mask = (
                torch.arange(max_t, device=wav.device).unsqueeze(0) < feat_lengths.unsqueeze(1)
            ).unsqueeze(-1)

            if self.logmel_floor_db is not None:
                if self.causal:
                    running_max = torch.cummax(log_mel, dim=1).values
                    log_mel = torch.maximum(log_mel, running_max - self.logmel_floor_db)
                else:
                    masked_log = log_mel.masked_fill(~valid_mask, -1e9)
                    sample_max = masked_log.amax(dim=(1, 2), keepdim=True)
                    log_mel = torch.maximum(log_mel, sample_max - self.logmel_floor_db)

            if self.causal:
                # Strictly causal cumulative CMVN over frames [0..t] (no future frame leakage).
                valid_f = valid_mask.to(log_mel.dtype)
                x_masked = log_mel * valid_f
                counts = torch.cumsum(valid_f, dim=1).clamp(min=1.0)
                cum_mean = torch.cumsum(x_masked, dim=1) / counts
                cum_sq = torch.cumsum(x_masked * x_masked, dim=1) / counts
                cum_var = (cum_sq - cum_mean * cum_mean).clamp(min=0.0)
                log_mel = (x_masked - cum_mean) / torch.sqrt(cum_var.clamp(min=1e-5))
                log_mel = log_mel * valid_f
            else:
                denom = valid_mask.sum(dim=1, keepdim=True).clamp(min=1)
                mean = (log_mel * valid_mask).sum(dim=1, keepdim=True) / denom
                var = (((log_mel - mean) * valid_mask) ** 2).sum(dim=1, keepdim=True) / denom
                log_mel = (log_mel - mean) / torch.sqrt(var.clamp(min=1e-5))
                log_mel = log_mel * valid_mask

            deltas = compute_deltas(
                log_mel, win_length=self.delta_win_length, causal=self.causal
            ) * valid_mask
            return log_mel, deltas, feat_lengths

    def forward(
        self,
        waveforms: torch.Tensor,
        waveform_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract features, apply SpecAugment if training, and stack every 2 frames (100Hz -> 50Hz)."""
        with torch.amp.autocast(device_type=waveforms.device.type, enabled=False):
            log_mel, deltas, lengths_100hz = self.extract_log_mel_and_delta(waveforms, waveform_lengths)

            if self.spec_augment is not None and self.training:
                log_mel, deltas = self.spec_augment(log_mel, deltas, lengths_100hz)

            feats = torch.cat([log_mel, deltas], dim=-1)

            b, t, d = feats.shape
            usable_t = (t // self.frame_stack) * self.frame_stack
            if usable_t == 0:
                feats = F.pad(feats, (0, 0, 0, self.frame_stack - t))
                usable_t = self.frame_stack
            else:
                feats = feats[:, :usable_t, :]

            stacked = feats.reshape(b, usable_t // self.frame_stack, d * self.frame_stack)
            lengths_50hz = torch.div(lengths_100hz, self.frame_stack, rounding_mode="floor").clamp(min=1)
            lengths_50hz = lengths_50hz.clamp(max=stacked.shape[1])
            return stacked, lengths_50hz
