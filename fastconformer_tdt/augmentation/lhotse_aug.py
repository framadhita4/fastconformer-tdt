"""Lhotse-native augmentation transforms and MUSAN (SLR17) / RIR (SLR28) recipe helpers."""

import os
import random
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from fastconformer_tdt.data.lhotse.common import (
    _require_lhotse,
    _resolve_shar_dirs,
    is_hf_shar_uri,
)
from fastconformer_tdt.data.lhotse.hf_source import resolve_hf_shar_fields

# Default augmentation presets aligned with the FastConformer-TDT fine-tuning recipe.
DEFAULT_SPEED_FACTORS: Tuple[float, ...] = (0.85, 0.9, 1.0, 1.1, 1.15)
DEFAULT_LOWPASS_FREQ_RANGE: Tuple[float, float] = (3500.0, 6000.0)
DEFAULT_VOLUME_SCALE_RANGE: Tuple[float, float] = (0.5, 1.5)


def prepare_musan_manifests(
    musan_dir: Union[str, os.PathLike],
    output_dir: Union[str, os.PathLike],
    *,
    download: bool = False,
    parts: Sequence[str] = ("music", "speech", "noise"),
    use_vocals: bool = True,
    sample_rate: Optional[int] = 16000,
) -> Dict[str, Any]:
    """Download (optional) and prepare MUSAN (SLR17) via `lhotse.recipes.musan`.

    Saves individual part manifests (written by Lhotse) plus a combined
    `musan_cuts.jsonl.gz` ready for `CutMix`.
    """
    lhotse, _ = _require_lhotse()
    from lhotse.recipes import download_musan, prepare_musan

    musan_path = os.fspath(musan_dir)
    out_path = os.fspath(output_dir)
    os.makedirs(out_path, exist_ok=True)

    if download:
        corpus_root = download_musan(target_dir=musan_path)
    else:
        corpus_root = musan_path

    manifests = prepare_musan(
        corpus_dir=corpus_root,
        output_dir=out_path,
        parts=tuple(parts),
        use_vocals=use_vocals,
    )

    cut_sets = []
    for part_name, part_dict in manifests.items():
        recs = part_dict["recordings"]
        if sample_rate is not None:
            recs = recs.resample(sample_rate)
        cs = lhotse.CutSet.from_manifests(recordings=recs)
        cut_sets.append(cs)

    combined_cuts = lhotse.CutSet.from_cuts(
        c for cs in cut_sets for c in cs
    )
    combined_path = os.path.join(out_path, "musan_cuts.jsonl.gz")
    combined_cuts.to_file(combined_path)
    return {
        "parts": manifests,
        "musan_cuts_path": combined_path,
        "num_cuts": len(combined_cuts),
    }


def prepare_rir_manifests(
    rir_dir: Union[str, os.PathLike],
    output_dir: Union[str, os.PathLike],
    *,
    download: bool = False,
    parts: Sequence[str] = ("real_rir", "sim_rir"),
    sample_rate: Optional[int] = 16000,
) -> Dict[str, Any]:
    """Download (optional) and prepare RIRs/Noises (SLR28) via `lhotse.recipes.rir_noise`.

    Saves combined `rir_recordings.jsonl.gz` (for `ReverbWithImpulseResponse`) and,
    if noise parts (`point_noise`, `iso_noise`) are included, `rir_noise_cuts.jsonl.gz`.
    """
    lhotse, _ = _require_lhotse()
    from lhotse.recipes import download_rir_noise, prepare_rir_noise

    rir_path = os.fspath(rir_dir)
    out_path = os.fspath(output_dir)
    os.makedirs(out_path, exist_ok=True)

    if download:
        corpus_root = download_rir_noise(target_dir=rir_path)
    else:
        corpus_root = rir_path

    manifests = prepare_rir_noise(
        corpus_dir=corpus_root,
        output_dir=out_path,
        parts=tuple(parts),
    )

    rir_recs_all = []
    noise_cuts_all = []
    for part_name, part_dict in manifests.items():
        if "recordings" in part_dict:
            recs = part_dict["recordings"]
            if sample_rate is not None:
                recs = recs.resample(sample_rate)
            if "rir" in part_name:
                rir_recs_all.extend(list(recs))
            else:
                noise_cuts_all.extend(list(lhotse.CutSet.from_manifests(recordings=recs)))
        elif "cuts" in part_dict and "noise" in part_name:
            cs = part_dict["cuts"]
            if sample_rate is not None:
                cs = cs.resample(sample_rate)
            noise_cuts_all.extend(list(cs))

    result: Dict[str, Any] = {"parts": manifests}
    if rir_recs_all:
        rir_set = lhotse.RecordingSet.from_recordings(rir_recs_all)
        rir_out = os.path.join(out_path, "rir_recordings.jsonl.gz")
        rir_set.to_file(rir_out)
        result["rir_recordings_path"] = rir_out
        result["num_rirs"] = len(rir_set)

    if noise_cuts_all:
        noise_set = lhotse.CutSet.from_cuts(noise_cuts_all)
        noise_out = os.path.join(out_path, "rir_noise_cuts.jsonl.gz")
        noise_set.to_file(noise_out)
        result["rir_noise_cuts_path"] = noise_out
        result["num_noise_cuts"] = len(noise_set)

    return result


def _split_paths(path_spec: str) -> List[str]:
    return [p.strip() for p in str(path_spec).split(",") if p.strip()]


def _is_shar_spec(path_spec: str) -> bool:
    """Return True if any comma-separated entry is an `hf://` URI or local Shar directory."""
    parts = _split_paths(path_spec)
    return bool(parts) and any(is_hf_shar_uri(p) or os.path.isdir(p) for p in parts)


def export_cutset_to_shar(
    source: Union[str, os.PathLike, Any],
    output_dir: Union[str, os.PathLike],
    *,
    shard_size: int = 500,
    audio_format: str = "flac",
    sample_rate: Optional[int] = 16000,
    chunk_sec: Optional[float] = None,
    mono_channel: Optional[int] = 0,
) -> Dict[str, Any]:
    """Export a Lhotse CutSet (or manifest path) to Lhotse Shar shards for low-RAM streaming.

    When `mono_channel` is set (default `0`), multi-channel recordings (e.g., 30-ch SLR28
    microphone-array RIRs) are reduced to that single channel without phase-smearing downmix,
    avoiding FLAC/FFmpeg's 8-channel limit and shrinking shard size / rolling-buffer RAM.
    """
    lhotse, _ = _require_lhotse()
    if shard_size < 1:
        raise ValueError(f"shard_size must be >= 1, got {shard_size}")

    if isinstance(source, (str, os.PathLike)):
        cs = lhotse.CutSet.from_file(os.fspath(source))
    else:
        cs = source

    if mono_channel is not None:
        ch_idx = int(mono_channel)

        def _to_single_channel(cut: Any) -> Any:
            if int(getattr(cut, "num_channels", 1) or 1) <= 1:
                return cut
            split_cuts = cut.to_mono(mono_downmix=False)
            return split_cuts[min(ch_idx, len(split_cuts) - 1)]

        cs = cs.map(_to_single_channel)

    if sample_rate is not None:
        cs = cs.resample(sample_rate)

    if chunk_sec is not None and chunk_sec > 0.0:
        cs = cs.cut_into_windows(duration=float(chunk_sec))

    out_path = os.fspath(output_dir)
    os.makedirs(out_path, exist_ok=True)
    written = cs.to_shar(
        output_dir=out_path,
        fields={"recording": str(audio_format)},
        shard_size=int(shard_size),
    )
    num_cuts = sum(
        1 for p in written.get("cuts", []) for _ in lhotse.CutSet.from_jsonl_lazy(p)
    )
    return {"output_dir": out_path, "num_cuts": num_cuts}


class _RollingCutStream:
    """Lazy, fixed-size rolling buffer over one or more local or `hf://` Lhotse Shar streams.

    The stream and buffer are created lazily inside the consuming process (DataLoader worker)
    so nothing is loaded eagerly into main-process RAM or duplicated across `fork()`.
    """

    def __init__(
        self,
        shar_dir: str,
        *,
        sample_rate: Optional[int] = 16000,
        buffer_size: int = 256,
        refresh_every: int = 4,
        seed: Union[int, str] = "randomized",
    ) -> None:
        if buffer_size < 1:
            raise ValueError(f"buffer_size must be >= 1, got {buffer_size}")
        if refresh_every < 1:
            raise ValueError(f"refresh_every must be >= 1, got {refresh_every}")
        self.shar_dir = str(shar_dir)
        self.sample_rate = sample_rate
        self.buffer_size = int(buffer_size)
        self.refresh_every = int(refresh_every)
        self.seed = seed

        self._rng: Optional[random.Random] = None
        self._iter: Optional[Any] = None
        self._buffer: List[Any] = []
        self._exhausted_once: bool = False
        self._draws: int = 0

    def __getstate__(self) -> Dict[str, Any]:
        return {
            "shar_dir": self.shar_dir,
            "sample_rate": self.sample_rate,
            "buffer_size": self.buffer_size,
            "refresh_every": self.refresh_every,
            "seed": self.seed,
            "_rng": None,
            "_iter": None,
            "_buffer": [],
            "_exhausted_once": False,
            "_draws": 0,
        }

    def _ensure_rng(self) -> random.Random:
        if self._rng is None:
            from lhotse.dataset.dataloading import resolve_seed

            resolved = resolve_seed(self.seed)
            self._rng = random.Random(resolved)
        return self._rng

    def _open_stream(self):
        lhotse, _ = _require_lhotse()
        rng = self._ensure_rng()
        stream_seed = rng.randint(0, 2**31 - 1)
        locations = _resolve_shar_dirs(self.shar_dir)
        if not locations:
            raise FileNotFoundError(f"No Lhotse Shar directory or `hf://` URI found: {self.shar_dir}")

        cut_sets = []
        for loc in locations:
            if is_hf_shar_uri(loc):
                resolved_fields, _ = resolve_hf_shar_fields(loc)
                cs = lhotse.CutSet.from_shar(
                    fields=resolved_fields,
                    split_for_dataloading=False,
                    shuffle_shards=True,
                    stateful_shuffle=True,
                    seed=stream_seed,
                )
            else:
                cs = lhotse.CutSet.from_shar(
                    in_dir=loc,
                    split_for_dataloading=False,
                    shuffle_shards=True,
                    stateful_shuffle=True,
                    seed=stream_seed,
                )
            cut_sets.append(cs)

        if len(cut_sets) == 1:
            return iter(cut_sets[0])
        return iter(lhotse.CutSet.mux(*cut_sets, stop_early=False, seed=stream_seed))

    def _next_cut(self) -> Any:
        if self._iter is None:
            self._iter = self._open_stream()
        try:
            cut = next(self._iter)
        except StopIteration:
            self._exhausted_once = True
            self._iter = self._open_stream()
            cut = next(self._iter)
        if self.sample_rate is not None:
            cut_sr = int(getattr(cut, "sampling_rate", self.sample_rate) or self.sample_rate)
            if cut_sr != self.sample_rate:
                cut = cut.resample(self.sample_rate)
        return cut

    def _fill_initial(self) -> None:
        while len(self._buffer) < self.buffer_size and not self._exhausted_once:
            if self._iter is None:
                self._iter = self._open_stream()
            try:
                cut = next(self._iter)
            except StopIteration:
                self._exhausted_once = True
                break
            if self.sample_rate is not None:
                cut_sr = int(getattr(cut, "sampling_rate", self.sample_rate) or self.sample_rate)
                if cut_sr != self.sample_rate:
                    cut = cut.resample(self.sample_rate)
            self._buffer.append(cut)
        if not self._buffer:
            raise RuntimeError(f"Streaming augmentation Shar source produced 0 cuts: {self.shar_dir}")

    def sample(self) -> Any:
        rng = self._ensure_rng()
        if not self._buffer:
            self._fill_initial()
        elif self._draws > 0 and self._draws % self.refresh_every == 0:
            # Refresh one random slot with the next cut from the looping stream.
            idx = rng.randrange(len(self._buffer))
            self._buffer[idx] = self._next_cut()
        self._draws += 1
        return rng.choice(self._buffer)


class StreamingReverbWithRIR:
    """Low-RAM streaming RIR reverberation backed by a fixed rolling buffer over Lhotse Shar."""

    def __init__(
        self,
        rir_shar_dir: str,
        *,
        sample_rate: Optional[int] = 16000,
        p: float = 0.2,
        normalize_output: bool = True,
        early_only: bool = False,
        preserve_id: bool = True,
        rir_channels: Sequence[int] = (0,),
        buffer_size: int = 256,
        refresh_every: int = 4,
        seed: Union[int, str] = "randomized",
    ) -> None:
        self.p = float(p)
        self.normalize_output = bool(normalize_output)
        self.early_only = bool(early_only)
        self.preserve_id = bool(preserve_id)
        self.rir_channels = list(rir_channels)
        self.stream = _RollingCutStream(
            rir_shar_dir,
            sample_rate=sample_rate,
            buffer_size=buffer_size,
            refresh_every=refresh_every,
            seed=seed,
        )

    def __call__(self, cuts: Any) -> Any:
        lhotse, _ = _require_lhotse()
        rng = self.stream._ensure_rng()
        out = []
        for cut in cuts:
            if rng.random() <= self.p:
                rir_cut = self.stream.sample()
                rir_rec = getattr(rir_cut, "recording", None)
                cut = cut.reverb_rir(
                    rir_recording=rir_rec,
                    normalize_output=self.normalize_output,
                    early_only=self.early_only,
                    affix_id=not self.preserve_id,
                    rir_channels=self.rir_channels,
                )
            out.append(cut)
        return lhotse.CutSet.from_cuts(out)


class StreamingCutMix:
    """Low-RAM streaming additive noise mixing backed by a fixed rolling buffer over Lhotse Shar."""

    def __init__(
        self,
        noise_shar_dir: str,
        *,
        sample_rate: Optional[int] = 16000,
        snr: Tuple[float, float] = (0.0, 20.0),
        p: float = 0.4,
        random_mix_offset: bool = True,
        preserve_id: bool = True,
        buffer_size: int = 256,
        refresh_every: int = 4,
        seed: Union[int, str] = "randomized",
    ) -> None:
        self.snr = (float(snr[0]), float(snr[1]))
        self.p = float(p)
        self.random_mix_offset = bool(random_mix_offset)
        self.preserve_id = bool(preserve_id)
        self.stream = _RollingCutStream(
            noise_shar_dir,
            sample_rate=sample_rate,
            buffer_size=buffer_size,
            refresh_every=refresh_every,
            seed=seed,
        )

    def __call__(self, cuts: Any) -> Any:
        lhotse, _ = _require_lhotse()
        rng = self.stream._ensure_rng()
        out = []
        for cut in cuts:
            if rng.random() <= self.p:
                noise_cut = self.stream.sample()
                mixed = lhotse.CutSet.from_cuts([cut]).mix(
                    cuts=lhotse.CutSet.from_cuts([noise_cut]),
                    duration=None,
                    snr=self.snr,
                    mix_prob=1.0,
                    preserve_id="left" if self.preserve_id else None,
                    seed=rng,
                    random_mix_offset=self.random_mix_offset,
                ).to_eager()
                cut = next(iter(mixed))
            out.append(cut)
        return lhotse.CutSet.from_cuts(out)


def load_lhotse_noise_cuts(
    path_spec: str,
    sample_rate: int = 16000,
):
    """Load one or more comma-separated Lhotse noise `CutSet` or `RecordingSet` manifests (eager metadata)."""
    lhotse, _ = _require_lhotse()
    all_cuts = []
    for path in _split_paths(path_spec):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Lhotse noise manifest not found: {path}")
        try:
            cs = lhotse.CutSet.from_file(path).to_eager()
        except Exception:
            recs = lhotse.RecordingSet.from_file(path).to_eager()
            cs = lhotse.CutSet.from_manifests(recordings=recs)
        if sample_rate is not None:
            cs = cs.resample(sample_rate)
        all_cuts.extend(list(cs))
    return lhotse.CutSet.from_cuts(all_cuts)


def load_lhotse_rir_recordings(
    path_spec: str,
    sample_rate: Optional[int] = 16000,
):
    """Load one or more comma-separated Lhotse RIR `RecordingSet` or `CutSet` manifests (eager metadata)."""
    lhotse, _ = _require_lhotse()
    all_recs = []
    for path in _split_paths(path_spec):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Lhotse RIR manifest not found: {path}")
        try:
            recs = lhotse.RecordingSet.from_file(path).to_eager()
        except Exception:
            cs = lhotse.CutSet.from_file(path).to_eager()
            recs = lhotse.RecordingSet.from_recordings(
                c.recording for c in cs if getattr(c, "recording", None) is not None
            )
        if sample_rate is not None:
            recs = recs.resample(sample_rate)
        all_recs.extend(list(recs))
    return lhotse.RecordingSet.from_recordings(all_recs)


def build_lhotse_cut_transforms(
    *,
    sample_rate: int = 16000,
    noise_cuts: Optional[Any] = None,
    noise_cuts_path: Optional[str] = None,
    noise_prob: float = 0.0,
    snr_db_range: Tuple[float, float] = (0.0, 20.0),
    rir_recordings: Optional[Any] = None,
    rir_recordings_path: Optional[str] = None,
    rir_prob: float = 0.0,
    rir_early_only: bool = False,
    speed_perturb_prob: float = 0.0,
    speed_perturb_factors: Sequence[float] = DEFAULT_SPEED_FACTORS,
    lowpass_prob: float = 0.0,
    lowpass_freq_range: Tuple[float, float] = DEFAULT_LOWPASS_FREQ_RANGE,
    volume_perturb_prob: float = 0.0,
    volume_scale_range: Tuple[float, float] = DEFAULT_VOLUME_SCALE_RANGE,
    aug_stream_buffer_size: int = 256,
    aug_stream_refresh_every: int = 4,
    seed: Union[int, str] = "randomized",
) -> List[Callable[[Any], Any]]:
    """Build ordered list of native Lhotse `cut_transforms` for on-the-fly ASR augmentation.

    When `rir_recordings_path` or `noise_cuts_path` points to a local Shar directory or
    `hf://` URI, uses lazy fixed-buffer streaming transforms (`StreamingReverbWithRIR` /
    `StreamingCutMix`) to keep RAM usage bounded across DataLoader workers.

    Order:
        1. `PerturbSpeed` (updates durations & supervision timestamps before mixing/reverb)
        2. `ReverbWithImpulseResponse` / `StreamingReverbWithRIR`
        3. `CutMix` / `StreamingCutMix` (additive noise from MUSAN/etc., `pad_to_longest=False`)
        4. `LowpassUsingResampling` (lightweight mic/bandwidth simulation)
        5. `PerturbVolume` (optional gain jitter)
    """
    _require_lhotse()
    from lhotse.dataset.cut_transforms import (
        CutMix,
        LowpassUsingResampling,
        PerturbSpeed,
        PerturbVolume,
        ReverbWithImpulseResponse,
    )

    transforms: List[Callable[[Any], Any]] = []

    if speed_perturb_prob > 0.0:
        factors = tuple(float(f) for f in speed_perturb_factors)
        if not factors:
            raise ValueError("speed_perturb_factors must be non-empty when speed_perturb_prob > 0.")
        rng_speed = random.Random(seed) if isinstance(seed, int) else None
        transforms.append(
            PerturbSpeed(
                factors=factors,
                p=float(speed_perturb_prob),
                randgen=rng_speed,
                preserve_id=True,
            )
        )

    if rir_prob > 0.0:
        if rir_recordings is None and rir_recordings_path and _is_shar_spec(rir_recordings_path):
            rir_seed = (seed + 1) if isinstance(seed, int) else seed
            transforms.append(
                StreamingReverbWithRIR(
                    rir_recordings_path,
                    sample_rate=sample_rate,
                    p=float(rir_prob),
                    normalize_output=True,
                    early_only=bool(rir_early_only),
                    preserve_id=True,
                    buffer_size=aug_stream_buffer_size,
                    refresh_every=aug_stream_refresh_every,
                    seed=rir_seed,
                )
            )
        else:
            if rir_recordings is None and rir_recordings_path:
                rir_recordings = load_lhotse_rir_recordings(
                    rir_recordings_path, sample_rate=sample_rate
                )
            rng_rir = random.Random(seed + 1) if isinstance(seed, int) else None
            transforms.append(
                ReverbWithImpulseResponse(
                    rir_recordings=rir_recordings,
                    p=float(rir_prob),
                    normalize_output=True,
                    early_only=bool(rir_early_only),
                    randgen=rng_rir,
                    preserve_id=True,
                )
            )

    if noise_prob > 0.0:
        if noise_cuts is None and noise_cuts_path and _is_shar_spec(noise_cuts_path):
            mix_seed = (seed + 2) if isinstance(seed, int) else seed
            transforms.append(
                StreamingCutMix(
                    noise_cuts_path,
                    sample_rate=sample_rate,
                    snr=(float(snr_db_range[0]), float(snr_db_range[1])),
                    p=float(noise_prob),
                    random_mix_offset=True,
                    preserve_id=True,
                    buffer_size=aug_stream_buffer_size,
                    refresh_every=aug_stream_refresh_every,
                    seed=mix_seed,
                )
            )
        else:
            if noise_cuts is None and noise_cuts_path:
                noise_cuts = load_lhotse_noise_cuts(noise_cuts_path, sample_rate=sample_rate)
            if noise_cuts is not None and len(noise_cuts) > 0:
                mix_seed = (seed + 2) if isinstance(seed, int) else seed
                transforms.append(
                    CutMix(
                        cuts=noise_cuts,
                        snr=(float(snr_db_range[0]), float(snr_db_range[1])),
                        p=float(noise_prob),
                        pad_to_longest=False,
                        random_mix_offset=True,
                        preserve_id=True,
                        seed=mix_seed,
                    )
                )

    if lowpass_prob > 0.0:
        lp_seed = (seed + 3) if isinstance(seed, int) else seed
        transforms.append(
            LowpassUsingResampling(
                p=float(lowpass_prob),
                frequencies_interval=(float(lowpass_freq_range[0]), float(lowpass_freq_range[1])),
                seed=lp_seed,
                preserve_id=True,
            )
        )

    if volume_perturb_prob > 0.0:
        rng_vol = random.Random(seed + 4) if isinstance(seed, int) else None
        transforms.append(
            PerturbVolume(
                p=float(volume_perturb_prob),
                scale_low=float(volume_scale_range[0]),
                scale_high=float(volume_scale_range[1]),
                randgen=rng_vol,
                preserve_id=True,
            )
        )

    return transforms
