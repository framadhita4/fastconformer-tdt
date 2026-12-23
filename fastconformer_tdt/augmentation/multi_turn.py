"""Multi-turn speech waveform and transcript concatenation utilities."""

from dataclasses import dataclass
import random
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from fastconformer_tdt.preprocessing.audio import resample_audio_array_mono
from fastconformer_tdt.preprocessing.text import normalize_text_for_mode


@dataclass
class MultiTurnTurn:
    """Single speaker turn input for multi-turn concatenation."""

    waveform: Union[np.ndarray, torch.Tensor]
    text: str
    sample_rate: int = 16000
    source_group: Optional[str] = None
    dataset: Optional[str] = None
    utt_id: Optional[str] = None


@dataclass
class MultiTurnSegmentInfo:
    """Turn-level timing and transcript metadata inside a concatenated recording."""

    start: float
    duration: float
    text: str
    source_group: Optional[str] = None
    dataset: Optional[str] = None
    utt_id: Optional[str] = None


@dataclass
class MultiTurnMixResult:
    """Concatenated multi-turn waveform, merged transcript, and turn offsets."""

    waveform: np.ndarray
    sample_rate: int
    duration: float
    text: str
    segments: List[MultiTurnSegmentInfo]


def _to_mono_float32_array(
    waveform: Union[np.ndarray, torch.Tensor],
    src_sr: int,
    target_sr: int,
) -> np.ndarray:
    if isinstance(waveform, torch.Tensor):
        arr = waveform.detach().cpu().numpy()
    else:
        arr = np.asarray(waveform)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    return resample_audio_array_mono(arr, int(src_sr), target_sr=int(target_sr))


def _normalize_turn_waveform(
    arr: np.ndarray,
    *,
    normalize_rms: bool,
    target_rms: float,
    max_gain_db: float,
    peak_limit: float,
) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32).copy()
    if out.size == 0:
        return out

    if normalize_rms:
        rms = float(np.sqrt(np.mean(np.square(out, dtype=np.float64))))
        if rms > 1e-7:
            max_gain = 10.0 ** (float(max_gain_db) / 20.0)
            min_gain = 10.0 ** (-float(max_gain_db) / 20.0)
            gain = min(max(float(target_rms) / rms, min_gain), max_gain)
            out *= np.float32(gain)

    peak = float(np.abs(out).max()) if out.size > 0 else 0.0
    if peak > peak_limit and peak > 0.0:
        out *= np.float32(peak_limit / peak)
    return out


def _apply_edge_fade(arr: np.ndarray, fade_samples: int) -> np.ndarray:
    if fade_samples <= 0 or arr.size < 2:
        return arr
    n = min(fade_samples, arr.size // 2)
    if n <= 0:
        return arr
    ramp = np.linspace(0.0, 1.0, num=n, endpoint=True, dtype=np.float32)
    arr[:n] *= ramp
    arr[-n:] *= ramp[::-1]
    return arr


def compose_multi_turn_speech(
    turns: Sequence[MultiTurnTurn],
    *,
    sample_rate: int = 16000,
    gap_sec_range: Tuple[float, float] = (0.15, 0.8),
    fade_sec: float = 0.005,
    normalize_rms: bool = True,
    target_rms: float = 0.08,
    max_gain_db: float = 18.0,
    peak_limit: float = 0.99,
    text_mode: str = "lowercase",
    numbers_to_words: Optional[bool] = None,
    rng: Optional[random.Random] = None,
) -> MultiTurnMixResult:
    """Concatenate multiple speech turns into one mono waveform with normalized levels and silence gaps."""
    if not turns:
        raise ValueError("`turns` must contain at least one MultiTurnTurn.")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    gap_min, gap_max = float(gap_sec_range[0]), float(gap_sec_range[1])
    if gap_min < 0.0 or gap_max < 0.0 or gap_min > gap_max:
        raise ValueError(f"Invalid gap_sec_range={gap_sec_range!r}; expected 0 <= min <= max.")
    if fade_sec < 0.0:
        raise ValueError(f"fade_sec must be >= 0, got {fade_sec}")
    if target_rms <= 0.0:
        raise ValueError(f"target_rms must be > 0, got {target_rms}")
    if max_gain_db < 0.0:
        raise ValueError(f"max_gain_db must be >= 0, got {max_gain_db}")
    if not (0.0 < peak_limit <= 1.0):
        raise ValueError(f"peak_limit must be in (0, 1], got {peak_limit}")

    prepared: List[Tuple[np.ndarray, str, MultiTurnTurn]] = []
    for turn in turns:
        norm_text = normalize_text_for_mode(
            str(turn.text or ""),
            text_mode=text_mode,
            numbers_to_words=numbers_to_words,
        )
        if not norm_text:
            continue
        wav = _to_mono_float32_array(turn.waveform, src_sr=turn.sample_rate, target_sr=sample_rate)
        if wav.size == 0:
            continue
        wav = _normalize_turn_waveform(
            wav,
            normalize_rms=normalize_rms,
            target_rms=target_rms,
            max_gain_db=max_gain_db,
            peak_limit=peak_limit,
        )
        wav = _apply_edge_fade(wav, int(round(fade_sec * sample_rate)))
        prepared.append((wav, norm_text, turn))

    if not prepared:
        raise ValueError("No valid non-empty turns remained after waveform/text preparation.")

    active_rng = rng if rng is not None else random.Random()
    pieces: List[np.ndarray] = []
    segments: List[MultiTurnSegmentInfo] = []
    cursor_samples = 0

    for idx, (wav, norm_text, turn) in enumerate(prepared):
        if idx > 0:
            gap_sec = active_rng.uniform(gap_min, gap_max)
            gap_samples = int(round(gap_sec * sample_rate))
            if gap_samples > 0:
                pieces.append(np.zeros(gap_samples, dtype=np.float32))
                cursor_samples += gap_samples

        start_sec = cursor_samples / float(sample_rate)
        dur_sec = wav.size / float(sample_rate)
        pieces.append(wav)
        cursor_samples += wav.size
        segments.append(
            MultiTurnSegmentInfo(
                start=start_sec,
                duration=dur_sec,
                text=norm_text,
                source_group=turn.source_group,
                dataset=turn.dataset,
                utt_id=turn.utt_id,
            )
        )

    merged_wav = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
    merged_wav = np.ascontiguousarray(merged_wav, dtype=np.float32)
    peak = float(np.abs(merged_wav).max()) if merged_wav.size > 0 else 0.0
    if peak > peak_limit and peak > 0.0:
        merged_wav = merged_wav * np.float32(peak_limit / peak)

    return MultiTurnMixResult(
        waveform=merged_wav,
        sample_rate=sample_rate,
        duration=merged_wav.size / float(sample_rate),
        text=" ".join(seg.text for seg in segments),
        segments=segments,
    )
