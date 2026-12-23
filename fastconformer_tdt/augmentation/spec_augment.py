"""SpecAugment spectral masking for static log-Mel and delta feature streams."""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


class SpecAugment(nn.Module):
    """SpecAugment matching Section 3.1 of the Granite 5.0 TurboCTC paper.

    - Frequency masks: up to 15 filters; count uniformly in {1, 2}; skipped with p=0.10.
    - Time masks: up to 24 frames; count uniformly in {0, ..., floor(0.03125 * T)}.
    - Identical time and frequency masks are applied to both static log-Mel and delta streams.
    """

    def __init__(
        self,
        freq_mask_max: int = 15,
        freq_mask_num_choices: Tuple[int, ...] = (1, 2),
        freq_mask_skip_prob: float = 0.10,
        time_mask_max: int = 24,
        time_mask_max_ratio: float = 0.03125,
        time_mask_width_ratio: Optional[float] = None,
        time_mask_num_range: Optional[Tuple[int, int]] = None,
    ) -> None:
        super().__init__()
        self.freq_mask_max = freq_mask_max
        self.freq_mask_num_choices = freq_mask_num_choices
        self.freq_mask_skip_prob = freq_mask_skip_prob
        self.time_mask_max = time_mask_max
        self.time_mask_max_ratio = time_mask_max_ratio
        self.time_mask_width_ratio = time_mask_width_ratio
        self.time_mask_num_range = time_mask_num_range
        self.enabled: bool = True

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable SpecAugment masking (e.g. during warmup)."""
        self.enabled = bool(enabled)

    def forward(
        self,
        static_feats: torch.Tensor,
        delta_feats: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply identical SpecAugment masks to static and delta streams."""
        if not self.training or not self.enabled:
            return static_feats, delta_feats

        batch_size, max_t, num_freq = static_feats.shape
        device = static_feats.device
        mask = torch.ones((batch_size, max_t, num_freq), device=device, dtype=static_feats.dtype)

        for b in range(batch_size):
            valid_t = int(lengths[b].item()) if lengths is not None else max_t

            if torch.rand(1).item() >= self.freq_mask_skip_prob and num_freq > 1:
                num_f_masks = self.freq_mask_num_choices[
                    int(torch.randint(len(self.freq_mask_num_choices), (1,)).item())
                ]
                for _ in range(num_f_masks):
                    f_len = int(torch.randint(0, min(self.freq_mask_max, num_freq) + 1, (1,)).item())
                    if f_len > 0:
                        f0 = int(torch.randint(0, num_freq - f_len + 1, (1,)).item())
                        mask[b, :, f0 : f0 + f_len] = 0.0

            if valid_t > 1:
                if self.time_mask_num_range is not None:
                    min_t_masks, max_t_masks = self.time_mask_num_range
                    num_t_masks = int(torch.randint(min_t_masks, max_t_masks + 1, (1,)).item())
                else:
                    max_time_masks = math.floor(self.time_mask_max_ratio * valid_t)
                    num_t_masks = (
                        int(torch.randint(0, max_time_masks + 1, (1,)).item())
                        if max_time_masks > 0
                        else 0
                    )

                max_t_width = min(self.time_mask_max, valid_t)
                if self.time_mask_width_ratio is not None:
                    ratio_width = max(1, math.floor(self.time_mask_width_ratio * valid_t))
                    max_t_width = min(max_t_width, ratio_width)

                for _ in range(num_t_masks):
                    t_len = int(torch.randint(0, max_t_width + 1, (1,)).item())
                    if t_len > 0:
                        t0 = int(torch.randint(0, valid_t - t_len + 1, (1,)).item())
                        mask[b, t0 : t0 + t_len, :] = 0.0

        return static_feats * mask, delta_feats * mask
