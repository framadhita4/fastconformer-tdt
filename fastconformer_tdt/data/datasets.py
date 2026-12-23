"""Map-style ASR datasets (JSONL manifest and synthetic smoke test) for Stage 1."""

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

from fastconformer_tdt.augmentation.waveform import add_background_noise
from fastconformer_tdt.data.records import UtteranceRecord, encode_utterance_text
from fastconformer_tdt.preprocessing.audio import load_audio_mono
from fastconformer_tdt.preprocessing.text import is_ctc_length_valid


class ManifestDataset(Dataset):
    """JSONL manifest dataset for Stage 1 CTC training and validation."""

    def __init__(
        self,
        manifest_path: str,
        sample_rate: int = 16000,
        noise_prob: float = 0.0,
        noise_snr_range: Tuple[float, float] = (-5.0, 20.0),
        noise_bank: Optional[List[torch.Tensor]] = None,
        min_duration_sec: float = 0.0,
        max_duration_sec: float = float("inf"),
        filter_ctc_invalid: bool = False,
        frame_rate_hz: float = 12.5,
        max_ctc_length_ratio: float = 0.75,
        tokenizer: Optional[Any] = None,
        text_mode: str = "lowercase",
        numbers_to_words: Optional[bool] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.noise_prob = noise_prob
        self.noise_snr_range = noise_snr_range
        self.noise_bank = noise_bank or []

        self.records: List[UtteranceRecord] = []
        self.raw_entries: List[dict] = []
        self.skipped_count = 0

        with open(manifest_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                dur = float(obj["duration"])
                if dur < min_duration_sec or dur > max_duration_sec:
                    self.skipped_count += 1
                    continue

                encoded = encode_utterance_text(
                    obj.get("text"),
                    precomputed_token_ids=obj.get("token_ids"),
                    tokenizer=tokenizer,
                    text_mode=text_mode,
                    numbers_to_words=numbers_to_words,
                )
                if encoded is None:
                    self.skipped_count += 1
                    continue
                text, token_ids = encoded

                if filter_ctc_invalid and not is_ctc_length_valid(
                    dur,
                    token_ids,
                    frame_rate_hz=frame_rate_hz,
                    max_length_ratio=max_ctc_length_ratio,
                ):
                    self.skipped_count += 1
                    continue

                audio_path = obj.get("audio_path") or ""
                utt_id = str(
                    obj.get("id")
                    or (os.path.splitext(os.path.basename(audio_path))[0] if audio_path else f"row_{line_idx}")
                )

                self.raw_entries.append(obj)
                self.records.append(
                    UtteranceRecord(
                        audio_path=audio_path,
                        duration_sec=dur,
                        dataset_name=obj.get("dataset", "default"),
                        token_ids=token_ids,
                        text=text,
                        utt_id=utt_id,
                    )
                )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rec = self.records[idx]
        wav = load_audio_mono(rec.audio_path, target_sr=self.sample_rate)

        if self.noise_prob > 0.0 and torch.rand(1).item() < self.noise_prob:
            noise = (
                self.noise_bank[int(torch.randint(len(self.noise_bank), (1,)).item())]
                if self.noise_bank
                else None
            )
            wav = add_background_noise(wav, noise=noise, snr_range=self.noise_snr_range)

        item: Dict[str, object] = {
            "waveform": wav,
            "tokens": torch.tensor(rec.token_ids, dtype=torch.long),
        }
        if rec.text is not None:
            item["text"] = rec.text
        return item


class SyntheticSmokeDataset(Dataset):
    """In-memory synthetic ASR dataset for verifying and testing Stage 1 CTC training."""

    def __init__(
        self,
        num_samples: int = 32,
        sample_rate: int = 16000,
        min_dur_sec: float = 1.5,
        max_dur_sec: float = 4.0,
        ctc_vocab_size: int = 16384,
        noise_prob: float = 0.25,
    ) -> None:
        self.sample_rate = sample_rate
        self.noise_prob = noise_prob
        self.ctc_vocab_size = ctc_vocab_size

        datasets = ["MLS", "YODAS", "Librispeech", "AMI"]
        g = torch.Generator().manual_seed(42)
        self.records: List[UtteranceRecord] = []
        for i in range(num_samples):
            dur = float(torch.empty(1).uniform_(min_dur_sec, max_dur_sec, generator=g).item())
            num_toks = max(3, int(dur * 3))
            toks = torch.randint(1, ctc_vocab_size, (num_toks,), generator=g).tolist()
            self.records.append(
                UtteranceRecord(
                    audio_path=None,
                    duration_sec=dur,
                    dataset_name=datasets[i % len(datasets)],
                    token_ids=toks,
                    text=f"sampel uji {i}",
                )
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rec = self.records[idx]
        num_samples = int(rec.duration_sec * self.sample_rate)
        t = torch.linspace(0.0, rec.duration_sec, num_samples)
        wav = 0.2 * torch.sin(2.0 * math.pi * 220.0 * t) + 0.05 * torch.randn(num_samples)

        if self.noise_prob > 0.0 and torch.rand(1).item() < self.noise_prob:
            wav = add_background_noise(wav)

        item: Dict[str, object] = {
            "waveform": wav,
            "tokens": torch.tensor(rec.token_ids, dtype=torch.long),
        }
        if rec.text is not None:
            item["text"] = rec.text
        return item
