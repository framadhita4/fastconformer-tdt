"""Batch collation helpers for FastConformer-TDT training."""

from typing import Dict, List

import torch


def collate_tdt_batch(batch: List[Dict[str, object]]) -> Dict[str, object]:
    """Collate variable-length waveforms and target TDT token sequences (supports empty targets)."""
    wavs = [item["waveform"] for item in batch]
    tokens = [item["tokens"] for item in batch]

    wav_lengths = torch.tensor([w.shape[0] for w in wavs], dtype=torch.long)
    max_wav = max(1, int(wav_lengths.max().item())) if wav_lengths.numel() > 0 else 1
    padded_wavs = torch.zeros((len(wavs), max_wav), dtype=wavs[0].dtype)
    for i, w in enumerate(wavs):
        if w.shape[0] > 0:
            padded_wavs[i, : w.shape[0]] = w

    target_lengths = torch.tensor([t.shape[0] for t in tokens], dtype=torch.long)
    max_tgt = int(target_lengths.max().item()) if target_lengths.numel() > 0 else 0
    padded_targets = torch.zeros((len(tokens), max_tgt), dtype=torch.long)
    for i, t in enumerate(tokens):
        if t.shape[0] > 0:
            padded_targets[i, : t.shape[0]] = t

    out: Dict[str, object] = {
        "waveforms": padded_wavs,
        "waveform_lengths": wav_lengths,
        "targets": padded_targets,
        "target_lengths": target_lengths,
    }
    if batch and "text" in batch[0]:
        out["texts"] = [str(item.get("text", "")) for item in batch]
    return out


# Compatibility alias for reused dataset helpers
collate_ctc_batch = collate_tdt_batch
