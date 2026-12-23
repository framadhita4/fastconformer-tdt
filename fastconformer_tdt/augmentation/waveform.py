"""Pure PyTorch waveform noise augmentation for Stage 1 training and Shar prep."""

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def add_background_noise(
    waveform: torch.Tensor,
    noise: Optional[torch.Tensor] = None,
    snr_range: Tuple[float, float] = (-5.0, 20.0),
) -> torch.Tensor:
    """Mix additive background noise at SNR sampled uniformly from [snr_min, snr_max] dB.

    If no external noise clip is supplied, generates smoothed synthetic noise fallback.
    """
    length = waveform.shape[-1]
    device = waveform.device
    dtype = waveform.dtype

    if noise is None or noise.numel() == 0:
        white = torch.randn_like(waveform)
        noise_seg = F.avg_pool1d(white.unsqueeze(0), kernel_size=3, stride=1, padding=1).squeeze(0)
    else:
        noise = noise.to(device=device, dtype=dtype)
        if noise.shape[-1] < length:
            reps = math.ceil(length / noise.shape[-1])
            noise_seg = noise.repeat(reps)[:length]
        elif noise.shape[-1] > length:
            start = int(torch.randint(0, noise.shape[-1] - length + 1, (1,)).item())
            noise_seg = noise[start : start + length]
        else:
            noise_seg = noise

    sig_power = waveform.pow(2).mean().clamp(min=1e-12)
    noise_power = noise_seg.pow(2).mean().clamp(min=1e-12)
    snr_db = float(torch.empty(1).uniform_(snr_range[0], snr_range[1]).item())
    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scale = torch.sqrt(target_noise_power / noise_power)
    return waveform + scale * noise_seg
