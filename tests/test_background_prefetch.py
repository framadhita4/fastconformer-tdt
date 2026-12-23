"""Tests for BackgroundBatchPrefetcher, DataLoader prefetch wiring, and train_tdt CLI flags."""

import time
from unittest.mock import patch

import pytest

from fastconformer_tdt.config import TrainConfig
from fastconformer_tdt.data.lhotse import dataset as lhotse_ds_mod
from fastconformer_tdt.data.prefetch import BackgroundBatchPrefetcher
from fastconformer_tdt.training import train_tdt as train_tdt_mod


class _SlowLoader:
    """Fake loader that sleeps per batch and supports repeated epoch iteration."""

    def __init__(self, batches_per_epoch: int, delay_sec: float) -> None:
        self.batches_per_epoch = batches_per_epoch
        self.delay_sec = delay_sec
        self.epoch_seen = 0

    def __iter__(self):
        ep = self.epoch_seen
        self.epoch_seen += 1
        for i in range(self.batches_per_epoch):
            time.sleep(self.delay_sec)
            yield {"id": (ep, i)}


class _FakeSampler:
    def __init__(self) -> None:
        self.epochs = []

    def set_epoch(self, ep: int) -> None:
        self.epochs.append(ep)


def test_background_prefetcher_overlaps_and_rolls_epochs():
    loader = _SlowLoader(batches_per_epoch=3, delay_sec=0.04)
    sampler = _FakeSampler()
    epoch_callbacks = []

    with BackgroundBatchPrefetcher(
        loader=loader,
        sampler=sampler,
        max_prefetch=4,
        start_epoch=0,
        on_epoch_start=epoch_callbacks.append,
    ) as prefetcher:
        t0 = time.monotonic()
        seen = []
        for _ in range(7):
            ep, batch, wait_sec = prefetcher.next_batch()
            seen.append((ep, batch["id"]))
            # Simulate GPU work overlapping the background producer
            time.sleep(0.05)
            assert wait_sec >= 0.0
        elapsed = time.monotonic() - t0

    assert seen == [
        (0, (0, 0)),
        (0, (0, 1)),
        (0, (0, 2)),
        (1, (1, 0)),
        (1, (1, 1)),
        (1, (1, 2)),
        (2, (2, 0)),
    ]
    assert sampler.epochs[:2] == [1, 2]
    assert epoch_callbacks[:2] == [1, 2]
    # Serial would be 7 * (0.04 + 0.05) = 0.63s; overlapped should be well below serial.
    assert elapsed < 0.52


def test_background_prefetcher_propagates_errors_and_closes_when_full():
    class _ErrLoader:
        def __iter__(self):
            yield {"ok": 1}
            raise RuntimeError("boom in loader")

    with BackgroundBatchPrefetcher(_ErrLoader(), max_prefetch=2) as prefetcher:
        _, b, _ = prefetcher.next_batch()
        assert b == {"ok": 1}
        with pytest.raises(RuntimeError, match="boom in loader"):
            prefetcher.next_batch()

    # Close cleanly even when the queue is completely saturated
    class _InfiniteLoader:
        def __iter__(self):
            while True:
                yield {"x": 1}

    p = BackgroundBatchPrefetcher(_InfiniteLoader(), max_prefetch=2)
    time.sleep(0.05)
    t0 = time.monotonic()
    p.close(timeout=2.0)
    assert time.monotonic() - t0 < 2.0


def test_background_prefetcher_empty_loader_raises_stop_iteration():
    class _EmptyLoader:
        def __iter__(self):
            return iter(())

    with BackgroundBatchPrefetcher(_EmptyLoader(), max_prefetch=2) as prefetcher:
        with pytest.raises(StopIteration):
            prefetcher.next_batch()


def test_lhotse_dataloader_sets_prefetch_factor_and_persistent_workers():
    captured = {}

    def _fake_dataloader(dataset, **kwargs):
        captured.update(kwargs)
        return "fake_loader"

    with (
        patch.object(lhotse_ds_mod, "load_lhotse_cuts", return_value=[]),
        patch.object(lhotse_ds_mod, "filter_cuts_for_ctc", return_value=[]),
        patch.object(lhotse_ds_mod, "build_lhotse_dynamic_sampler", return_value="fake_sampler"),
        patch.object(lhotse_ds_mod, "DataLoader", side_effect=_fake_dataloader),
    ):
        lhotse_ds_mod.build_lhotse_dataloader(
            cuts_path="dummy.jsonl",
            num_workers=2,
            prefetch_factor=6,
            persistent_workers=True,
        )
    assert captured["num_workers"] == 2
    assert captured["prefetch_factor"] == 6
    assert captured["persistent_workers"] is True

    captured.clear()
    with (
        patch.object(lhotse_ds_mod, "load_lhotse_cuts", return_value=[]),
        patch.object(lhotse_ds_mod, "filter_cuts_for_ctc", return_value=[]),
        patch.object(lhotse_ds_mod, "build_lhotse_dynamic_sampler", return_value="fake_sampler"),
        patch.object(lhotse_ds_mod, "DataLoader", side_effect=_fake_dataloader),
    ):
        lhotse_ds_mod.build_lhotse_dataloader(
            cuts_path="dummy.jsonl",
            num_workers=0,
            prefetch_factor=6,
            persistent_workers=True,
        )
    assert "prefetch_factor" not in captured
    assert "persistent_workers" not in captured


def test_train_tdt_prefetch_cli_flags():
    args = train_tdt_mod._parse_args(
        [
            "--preset",
            "full",
            "--prefetch_batches",
            "12",
            "--prefetch_factor",
            "6",
            "--hf_prefetch_ahead",
            "4",
        ]
    )
    cfg = TrainConfig.full()
    train_tdt_mod._apply_cli_overrides(cfg, args)
    assert cfg.prefetch_batches == 12
    assert cfg.prefetch_factor == 6
    assert cfg.hf_prefetch_ahead == 4
