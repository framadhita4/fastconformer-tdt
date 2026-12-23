"""Waveform, multi-turn, and spectrogram augmentation utilities for Granite 5.0 TurboCTC."""

from fastconformer_tdt.augmentation.multi_turn import (
    MultiTurnMixResult,
    MultiTurnSegmentInfo,
    MultiTurnTurn,
    compose_multi_turn_speech,
)
from fastconformer_tdt.augmentation.spec_augment import SpecAugment
from fastconformer_tdt.augmentation.waveform import add_background_noise

__all__ = [
    "MultiTurnMixResult",
    "MultiTurnSegmentInfo",
    "MultiTurnTurn",
    "SpecAugment",
    "add_background_noise",
    "compose_multi_turn_speech",
]
