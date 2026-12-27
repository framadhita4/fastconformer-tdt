"""DynamicBucketingSampler, PyTorch LhotseCTCDataset, and DataLoader factory."""

import itertools
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from fastconformer_tdt.augmentation.waveform import add_background_noise
from fastconformer_tdt.data.collate import collate_ctc_batch
from fastconformer_tdt.data.lhotse.common import (
    _extract_cut_text,
    _require_lhotse,
)
from fastconformer_tdt.data.lhotse.cuts import filter_cuts_for_ctc, load_lhotse_cuts
from fastconformer_tdt.data.records import encode_utterance_text


def _count_or_peek_cuts(cuts: Any, limit: int) -> int:
    """Count up to `limit` cuts without fully exhausting an infinite or huge CutSet."""
    count = 0
    for _ in cuts:
        count += 1
        if count >= limit:
            break
    return count


def build_lhotse_dynamic_sampler(
    cuts: Any,
    max_duration: float = 180.0,
    max_cuts: Optional[int] = None,
    num_buckets: int = 10,
    shuffle: bool = True,
    drop_last: bool = False,
    buffer_size: int = 2000,
    num_cuts_for_bins_estimate: int = 2000,
    duration_bins: Optional[List[float]] = None,
    rank: Optional[int] = None,
    world_size: Optional[int] = None,
    seed: Union[int, str] = 0,
    sync_buckets: bool = True,
    constraint: Optional[Any] = None,
    extra_cuts: Tuple[Any, ...] = (),
    cuts_for_bins_estimate: Optional[Any] = None,
):
    """Build Lhotse `DynamicBucketingSampler` with safe handling for small datasets."""
    _, DynamicBucketingSampler = _require_lhotse()

    effective_bins = duration_bins
    effective_num_buckets = num_buckets

    if effective_bins is None:
        if cuts_for_bins_estimate is not None:
            from lhotse.dataset.sampling.dynamic_bucketing import (
                TimeConstraint,
                estimate_duration_buckets,
            )

            sample_cuts = list(itertools.islice(cuts_for_bins_estimate, num_cuts_for_bins_estimate))
            if len(sample_cuts) < 2:
                effective_bins = []
            else:
                effective_num_buckets = min(num_buckets, len(sample_cuts))
                if effective_num_buckets < 2:
                    effective_bins = []
                else:
                    eff_constraint = (
                        constraint
                        if constraint is not None
                        else TimeConstraint(max_duration=max_duration, max_cuts=max_cuts)
                    )
                    effective_bins = estimate_duration_buckets(
                        sample_cuts,
                        num_buckets=effective_num_buckets,
                        constraint=eff_constraint,
                    )
        else:
            # DynamicBucketingSampler asserts `num_buckets <= n_estimated_cuts` and `num_buckets > 1`.
            # Peek up to `max(2, num_buckets)` items so small dev/overfit subsets never raise AssertionError.
            n_peek = _count_or_peek_cuts(cuts, max(2, num_buckets))
            if n_peek < 2:
                effective_bins = []
            elif n_peek < num_buckets:
                effective_num_buckets = n_peek

    sampler_kwargs: Dict[str, Any] = {
        "max_duration": max_duration,
        "max_cuts": max_cuts,
        "constraint": constraint,
        "num_buckets": effective_num_buckets,
        "shuffle": shuffle,
        "drop_last": drop_last,
        "duration_bins": effective_bins,
        "num_cuts_for_bins_estimate": num_cuts_for_bins_estimate,
        "buffer_size": buffer_size,
        "world_size": world_size,
        "rank": rank,
        "seed": seed,
        "sync_buckets": sync_buckets,
    }
    return DynamicBucketingSampler(cuts, *extra_cuts, **sampler_kwargs)


def _cut_to_mono_waveform(cut: Any, target_sr: int) -> torch.Tensor:
    """Decode and resample a Lhotse Cut into a 1D float32 torch Tensor."""
    cut_sr = int(getattr(cut, "sampling_rate", target_sr) or target_sr)
    if cut_sr != target_sr:
        cut = cut.resample(target_sr)
    arr = cut.load_audio()
    if arr.ndim > 1:
        arr = arr.mean(axis=0) if arr.shape[0] > 1 else arr[0]
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))


class LhotseCTCDataset(Dataset):
    """PyTorch Dataset consuming Lhotse `CutSet` batches yielded by `DynamicBucketingSampler`."""

    def __init__(
        self,
        sample_rate: int = 16000,
        tokenizer: Optional[Any] = None,
        noise_prob: float = 0.0,
        noise_snr_range: Tuple[float, float] = (-5.0, 20.0),
        noise_bank: Optional[List[torch.Tensor]] = None,
        normalize_text: bool = True,
        text_mode: str = "pnc",
        numbers_to_words: Optional[bool] = False,
        cut_transforms: Optional[Sequence[Callable[[Any], Any]]] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.tokenizer = tokenizer
        self.noise_prob = noise_prob
        self.noise_snr_range = noise_snr_range
        self.noise_bank = noise_bank or []
        self.normalize_text = normalize_text
        self.text_mode = text_mode
        self.numbers_to_words = numbers_to_words
        self.cut_transforms = list(cut_transforms) if cut_transforms else []

    def _encode_cut(self, cut: Any) -> Tuple[str, List[int]]:
        raw_text = _extract_cut_text(cut)
        custom = getattr(cut, "custom", None) or {}
        precomputed = (
            custom.get("token_ids")
            if self.tokenizer is None and isinstance(custom, dict)
            else None
        )
        encoded = encode_utterance_text(
            raw_text,
            precomputed_token_ids=precomputed,
            tokenizer=self.tokenizer,
            normalize=self.normalize_text,
            text_mode=self.text_mode,
            numbers_to_words=self.numbers_to_words,
        )
        if encoded is None:
            raise ValueError(
                "LhotseCTCDataset requires `tokenizer` when cuts do not carry `custom['token_ids']`."
            )
        clean_text, token_ids = encoded
        return str(clean_text or ""), token_ids

    def __getitem__(self, cuts: Any) -> Dict[str, Any]:
        for tfn in self.cut_transforms:
            cuts = tfn(cuts)

        items: List[Dict[str, object]] = []
        for cut in cuts:
            text, token_ids = self._encode_cut(cut)
            if not token_ids:
                continue

            wav = _cut_to_mono_waveform(cut, target_sr=self.sample_rate)

            if self.noise_prob > 0.0 and torch.rand(1).item() < self.noise_prob:
                noise = (
                    self.noise_bank[int(torch.randint(len(self.noise_bank), (1,)).item())]
                    if self.noise_bank
                    else None
                )
                wav = add_background_noise(wav, noise=noise, snr_range=self.noise_snr_range)

            items.append(
                {
                    "waveform": wav,
                    "tokens": torch.tensor(token_ids, dtype=torch.long),
                    "text": text,
                }
            )

        if not items:
            raise RuntimeError(
                "LhotseCTCDataset produced an empty batch; filter cuts upfront with `filter_cuts_for_ctc`."
            )

        return collate_ctc_batch(items)


def has_lhotse_source(cfg: Any, val: bool = False) -> bool:
    """Return True if `cfg` specifies a Lhotse CutSet, RecordingSet, or Shar data source."""
    if val:
        return bool(
            getattr(cfg, "val_lhotse_cuts_path", None)
            or getattr(cfg, "val_lhotse_shar_dir", None)
        )
    return bool(
        getattr(cfg, "lhotse_shar_dir", None)
        or getattr(cfg, "lhotse_cuts_path", None)
        or getattr(cfg, "lhotse_recordings_path", None)
    )


def build_lhotse_dataloader(
    *,
    cuts_path: Optional[str] = None,
    recordings_path: Optional[str] = None,
    supervisions_path: Optional[str] = None,
    shar_dir: Optional[str] = None,
    sample_rate: int = 16000,
    max_duration: float = 180.0,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 25.0,
    filter_ctc_invalid: bool = False,
    frame_rate_hz: float = 12.5,
    max_ctc_length_ratio: float = 0.75,
    tokenizer: Optional[Any] = None,
    noise_prob: float = 0.0,
    noise_snr_range: Tuple[float, float] = (-5.0, 20.0),
    noise_bank: Optional[List[torch.Tensor]] = None,
    num_buckets: int = 10,
    buffer_size: int = 2000,
    shuffle: bool = True,
    shuffle_shards: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
    rank: int = 0,
    world_size: int = 1,
    seed: int = 0,
    text_mode: str = "pnc",
    numbers_to_words: Optional[bool] = False,
    balance_alpha: Optional[float] = None,
    corpus_weights: Optional[Union[str, Sequence[float]]] = None,
    cut_transforms: Optional[Sequence[Callable[[Any], Any]]] = None,
) -> Tuple[DataLoader, Any]:
    """Build a PyTorch `DataLoader` backed by lazy Lhotse `CutSet` + `DynamicBucketingSampler`."""
    cuts = load_lhotse_cuts(
        cuts_path=cuts_path,
        recordings_path=recordings_path,
        supervisions_path=supervisions_path,
        shar_dir=shar_dir,
        split_for_dataloading=False,
        shuffle_shards=shuffle_shards if shuffle else False,
        stateful_shuffle=shuffle,
        seed=seed,
        trim_to_supervisions=bool(recordings_path and not cuts_path and not shar_dir),
        balance_alpha=balance_alpha,
        corpus_weights=corpus_weights,
        balance_corpora=shuffle,
    )
    cuts = filter_cuts_for_ctc(
        cuts,
        min_duration_sec=min_duration_sec,
        max_duration_sec=max_duration_sec,
        tokenizer=tokenizer,
        filter_ctc_invalid=filter_ctc_invalid,
        frame_rate_hz=frame_rate_hz,
        max_ctc_length_ratio=max_ctc_length_ratio,
        text_mode=text_mode,
        numbers_to_words=numbers_to_words,
    )
    cuts_for_bins = None
    if shuffle and shar_dir is not None and not cuts_path and not recordings_path:
        cuts_only = load_lhotse_cuts(
            shar_dir=shar_dir,
            split_for_dataloading=False,
            shuffle_shards=shuffle_shards if shuffle else False,
            stateful_shuffle=shuffle,
            seed=seed,
            trim_to_supervisions=False,
            balance_alpha=balance_alpha,
            corpus_weights=corpus_weights,
            balance_corpora=shuffle,
            cuts_only=True,
        )
        cuts_for_bins = filter_cuts_for_ctc(
            cuts_only,
            min_duration_sec=min_duration_sec,
            max_duration_sec=max_duration_sec,
            tokenizer=tokenizer,
            filter_ctc_invalid=filter_ctc_invalid,
            frame_rate_hz=frame_rate_hz,
            max_ctc_length_ratio=max_ctc_length_ratio,
            text_mode=text_mode,
            numbers_to_words=numbers_to_words,
        )
    sampler = build_lhotse_dynamic_sampler(
        cuts,
        max_duration=max_duration,
        num_buckets=num_buckets,
        shuffle=shuffle,
        buffer_size=buffer_size,
        rank=rank,
        world_size=max(1, world_size),
        seed=seed,
        cuts_for_bins_estimate=cuts_for_bins,
    )
    dataset = LhotseCTCDataset(
        sample_rate=sample_rate,
        tokenizer=tokenizer,
        noise_prob=noise_prob,
        noise_snr_range=noise_snr_range,
        noise_bank=noise_bank,
        text_mode=text_mode,
        numbers_to_words=numbers_to_words,
        cut_transforms=cut_transforms,
    )
    worker_init_fn = None
    if num_workers > 0:
        from lhotse.dataset.dataloading import make_worker_init_fn

        worker_init_fn = make_worker_init_fn(
            rank=rank,
            world_size=max(1, world_size),
            set_different_node_and_worker_seeds=True,
            seed=int(seed),
        )
    loader = DataLoader(
        dataset,
        sampler=sampler,
        batch_size=None,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=worker_init_fn,
    )
    return loader, sampler
