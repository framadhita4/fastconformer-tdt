"""Duration-based batch samplers for balanced multi-corpus and length-bucketed batching."""

import math
import random
from typing import Dict, Iterator, List, Optional, Sequence

import torch
from torch.utils.data import Sampler

from fastconformer_tdt.data.records import UtteranceRecord


class BalancedDurationBatchSampler(Sampler[List[int]]):
    """Balanced multi-corpus sampling (p_d ~ H_d^alpha) with dynamic duration-budget batching."""

    def __init__(
        self,
        records: Sequence[UtteranceRecord],
        max_batch_duration_sec: float = 448.0,
        alpha: float = 0.8,
        num_batches: Optional[int] = None,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.records = records
        self.max_batch_duration_sec = max_batch_duration_sec
        self.alpha = alpha
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self.epoch = 0

        self.dataset_indices: Dict[str, List[int]] = {}
        dataset_durations: Dict[str, float] = {}
        for idx, rec in enumerate(records):
            self.dataset_indices.setdefault(rec.dataset_name, []).append(idx)
            dataset_durations[rec.dataset_name] = (
                dataset_durations.get(rec.dataset_name, 0.0) + rec.duration_sec
            )

        self.dataset_names = sorted(self.dataset_indices.keys())
        weights = torch.tensor(
            [max(dataset_durations[name], 1e-6) ** alpha for name in self.dataset_names],
            dtype=torch.float64,
        )
        self.dataset_probs = weights / weights.sum()

        total_dur = sum(r.duration_sec for r in records)
        self.num_batches = num_batches or max(1, math.ceil(total_dur / max_batch_duration_sec / world_size))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def state_dict(self) -> Dict[str, int]:
        return {"epoch": self.epoch, "seed": self.seed, "num_batches": self.num_batches}

    def load_state_dict(self, state_dict: Dict[str, int]) -> None:
        self.epoch = int(state_dict.get("epoch", 0))

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        gen = torch.Generator().manual_seed(self.seed + self.epoch * 10007 + self.rank)

        for _ in range(self.num_batches):
            batch: List[int] = []
            cur_dur = 0.0
            while True:
                ds_choice = int(torch.multinomial(self.dataset_probs, 1, generator=gen).item())
                ds_name = self.dataset_names[ds_choice]
                pool = self.dataset_indices[ds_name]
                sample_idx = pool[int(torch.randint(len(pool), (1,), generator=gen).item())]
                rec_dur = self.records[sample_idx].duration_sec

                if batch and (cur_dur + rec_dur > self.max_batch_duration_sec):
                    break
                batch.append(sample_idx)
                cur_dur += rec_dur
                if cur_dur >= self.max_batch_duration_sec:
                    break
            yield batch


class BucketedDurationBatchSampler(Sampler[List[int]]):
    """Length-bucketed dynamic duration batch sampler to minimize padding waste."""

    def __init__(
        self,
        records: Sequence[UtteranceRecord],
        max_batch_duration_sec: float = 150.0,
        num_batches: Optional[int] = None,
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        shuffle: bool = True,
        length_jitter: float = 0.15,
    ) -> None:
        self.records = records
        self.max_batch_duration_sec = max_batch_duration_sec
        self.seed = seed
        self.rank = rank
        self.world_size = max(1, world_size)
        self.shuffle = shuffle
        self.length_jitter = length_jitter
        self.epoch = 0

        self._cached_len = num_batches or len(self._build_batches(epoch=0))

    def _build_batches(self, epoch: int) -> List[List[int]]:
        rng = random.Random(self.seed + epoch * 10007)
        indices = list(range(len(self.records)))
        if self.shuffle:
            indices.sort(
                key=lambda idx: self.records[idx].duration_sec
                * (1.0 + rng.uniform(-self.length_jitter, self.length_jitter))
            )
        else:
            indices.sort(key=lambda idx: self.records[idx].duration_sec)

        batches: List[List[int]] = []
        cur_batch: List[int] = []
        cur_max_dur = 0.0
        for idx in indices:
            dur = self.records[idx].duration_sec
            cand_max = max(cur_max_dur, dur)
            if cur_batch and (len(cur_batch) + 1) * cand_max > self.max_batch_duration_sec:
                batches.append(cur_batch)
                cur_batch = [idx]
                cur_max_dur = dur
            else:
                cur_batch.append(idx)
                cur_max_dur = cand_max
        if cur_batch:
            batches.append(cur_batch)

        if self.shuffle:
            rng.shuffle(batches)

        if self.world_size > 1 and len(batches) >= self.world_size:
            batches = batches[self.rank :: self.world_size]
        return batches

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def state_dict(self) -> Dict[str, int]:
        return {"epoch": self.epoch, "seed": self.seed, "num_batches": self._cached_len}

    def load_state_dict(self, state_dict: Dict[str, int]) -> None:
        self.epoch = int(state_dict.get("epoch", 0))

    def __len__(self) -> int:
        return self._cached_len

    def __iter__(self) -> Iterator[List[int]]:
        batches = self._build_batches(self.epoch)
        if self._cached_len <= len(batches):
            yield from batches[: self._cached_len]
        else:
            yielded = 0
            sub_epoch = self.epoch
            while yielded < self._cached_len:
                for b in batches:
                    yield b
                    yielded += 1
                    if yielded >= self._cached_len:
                        break
                sub_epoch += 1
                batches = self._build_batches(sub_epoch)
