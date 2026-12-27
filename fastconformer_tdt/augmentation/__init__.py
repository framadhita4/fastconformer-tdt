"""Waveform, multi-turn, Lhotse-native, and spectrogram augmentation utilities."""

from fastconformer_tdt.augmentation.lhotse_aug import (
    DEFAULT_LOWPASS_FREQ_RANGE,
    DEFAULT_SPEED_FACTORS,
    DEFAULT_VOLUME_SCALE_RANGE,
    StreamingCutMix,
    StreamingReverbWithRIR,
    build_lhotse_cut_transforms,
    export_cutset_to_shar,
    load_lhotse_noise_cuts,
    load_lhotse_rir_recordings,
    prepare_musan_manifests,
    prepare_rir_manifests,
)
from fastconformer_tdt.augmentation.multi_turn import (
    MultiTurnMixResult,
    MultiTurnSegmentInfo,
    MultiTurnTurn,
    compose_multi_turn_speech,
)
from fastconformer_tdt.augmentation.spec_augment import SpecAugment
from fastconformer_tdt.augmentation.waveform import add_background_noise

__all__ = [
    "DEFAULT_LOWPASS_FREQ_RANGE",
    "DEFAULT_SPEED_FACTORS",
    "DEFAULT_VOLUME_SCALE_RANGE",
    "MultiTurnMixResult",
    "MultiTurnSegmentInfo",
    "MultiTurnTurn",
    "SpecAugment",
    "StreamingCutMix",
    "StreamingReverbWithRIR",
    "add_background_noise",
    "build_lhotse_cut_transforms",
    "compose_multi_turn_speech",
    "export_cutset_to_shar",
    "load_lhotse_noise_cuts",
    "load_lhotse_rir_recordings",
    "prepare_musan_manifests",
    "prepare_rir_manifests",
]
