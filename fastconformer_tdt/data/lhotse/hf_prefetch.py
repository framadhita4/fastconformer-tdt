"""Background next-shard prefetching and re-iterable CutSet wrapper for HF Shar streams."""

import os
import random
import shlex
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, wait as futures_wait
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

from fastconformer_tdt.data.lhotse.common import _is_hf_shar_quiet, _require_lhotse
from fastconformer_tdt.data.lhotse.hf_cache import (
    _download_or_open_cached_hf_url,
    _get_hf_cache_path,
    _get_hf_shar_cache_settings,
    _log_hf,
)
from fastconformer_tdt.data.lhotse.hf_stream import _get_hf_auth_headers

_DEFAULT_HF_SHAR_PREFETCH_AHEAD = 2
_GLOBAL_PREFETCH_SEM = threading.Semaphore(2)


def _get_hf_shar_prefetch_ahead() -> int:
    raw = os.environ.get("TURBOCTC_HF_SHAR_PREFETCH", str(_DEFAULT_HF_SHAR_PREFETCH_AHEAD))
    try:
        return max(0, int(raw))
    except ValueError:
        return _DEFAULT_HF_SHAR_PREFETCH_AHEAD


def _parse_hf_pipe_source(source: str) -> Optional[Tuple[str, Optional[str], Optional[str], str]]:
    """Extract `(url, hf_repo, hf_file, hf_revision)` from a `pipe:... --stream-hf-url ...` source."""
    if not isinstance(source, str) or not source.startswith("pipe:"):
        return None
    try:
        tokens = shlex.split(source[len("pipe:") :])
    except ValueError:
        return None

    url: Optional[str] = None
    hf_repo: Optional[str] = None
    hf_file: Optional[str] = None
    hf_revision = "main"
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--stream-hf-url" and i + 1 < len(tokens):
            url = tokens[i + 1]
            i += 2
        elif tok == "--hf-repo" and i + 1 < len(tokens):
            hf_repo = tokens[i + 1]
            i += 2
        elif tok == "--hf-file" and i + 1 < len(tokens):
            hf_file = tokens[i + 1]
            i += 2
        elif tok == "--hf-revision" and i + 1 < len(tokens):
            hf_revision = tokens[i + 1] or "main"
            i += 2
        else:
            i += 1
    if not url:
        return None
    return url, hf_repo, hf_file, hf_revision


def _prefetch_hf_shard_to_cache(
    cut_source: str,
    rec_source: str,
    *,
    cache_dir: str,
    max_cache_bytes: int,
    min_free_bytes: int,
    timeout: float,
    max_retries: int,
    keep_paths_fn: Callable[[], Set[str]],
    stop_event: threading.Event,
) -> None:
    """Download a `(cuts, recording)` shard pair into the rolling cache in the background."""
    if stop_event.is_set():
        return
    acquired = False
    while not stop_event.is_set():
        if _GLOBAL_PREFETCH_SEM.acquire(timeout=0.5):
            acquired = True
            break
    if not acquired:
        return
    try:
        headers = _get_hf_auth_headers()
        for src in (cut_source, rec_source):
            if stop_event.is_set():
                return
            parsed = _parse_hf_pipe_source(src)
            if parsed is None:
                continue
            url, hf_repo, hf_file, hf_revision = parsed
            try:
                fh = _download_or_open_cached_hf_url(
                    url,
                    headers,
                    cache_dir=cache_dir,
                    max_cache_bytes=max_cache_bytes,
                    min_free_bytes=min_free_bytes,
                    timeout=timeout,
                    max_retries=max_retries,
                    hf_repo=hf_repo,
                    hf_file=hf_file,
                    hf_revision=hf_revision,
                    extra_keep_paths=keep_paths_fn(),
                    stop_event=stop_event,
                    skip_if_cache_full=True,
                )
                if fh is not None:
                    fh.close()
            except Exception as exc:
                if not stop_event.is_set():
                    _log_hf(
                        f"[HF Shar] Background prefetch skipped for {hf_file or url} ({exc!r}); "
                        f"foreground stream will retry if needed."
                    )
    finally:
        _GLOBAL_PREFETCH_SEM.release()


class _PrefetchingHFSharCutSet:
    """Re-iterable lazy CutSet over HF Shar shards with deterministic shuffling and background next-shard prefetching."""

    def __init__(
        self,
        cut_sources: Sequence[str],
        rec_sources: Sequence[str],
        *,
        shuffle_shards: bool = False,
        stateful_shuffle: bool = True,
        seed: Union[int, str] = 42,
        slice_length: Optional[int] = None,
        prefetch_ahead: Optional[int] = None,
    ) -> None:
        self.cut_sources = list(cut_sources)
        self.rec_sources = list(rec_sources)
        self.shuffle_shards = shuffle_shards
        self.stateful_shuffle = stateful_shuffle
        self.seed = seed
        self.slice_length = slice_length
        self.prefetch_ahead = prefetch_ahead
        self._explicit_epoch: Optional[int] = None
        self._iter_count = 0

    def set_epoch(self, epoch: int) -> None:
        self._explicit_epoch = int(epoch)

    def _shard_order(self, epoch_key: int) -> List[int]:
        indices = list(range(len(self.cut_sources)))
        if self.shuffle_shards:
            rng = random.Random(f"{self.seed}:{epoch_key}")
            rng.shuffle(indices)
        return indices

    def __iter__(self):
        lhotse, _ = _require_lhotse()
        if self._explicit_epoch is not None:
            epoch_key = self._explicit_epoch
            self._explicit_epoch = None
        elif self.stateful_shuffle:
            epoch_key = self._iter_count
        else:
            epoch_key = 0
        self._iter_count += 1

        order = self._shard_order(epoch_key)
        use_cache, cache_dir, max_cache_bytes, min_free_bytes, timeout, max_retries = (
            _get_hf_shar_cache_settings()
        )
        ahead = (
            _get_hf_shar_prefetch_ahead()
            if self.prefetch_ahead is None
            else max(0, int(self.prefetch_ahead))
        )
        eff_ahead = ahead if (use_cache and len(order) > 1) else 0

        stop_event = threading.Event()
        window_lock = threading.Lock()
        active_keep_paths: Set[str] = set()
        pending: Dict[int, Any] = {}
        executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(
                max_workers=min(eff_ahead, 4),
                thread_name_prefix="hf-shar-prefetch",
            )
            if eff_ahead > 0
            else None
        )

        def _get_keep_paths() -> Set[str]:
            with window_lock:
                return set(active_keep_paths)

        def _update_window_keep_paths(start_pos: int) -> None:
            keep: Set[str] = set()
            end_pos = min(len(order), start_pos + eff_ahead + 1)
            for p in range(start_pos, end_pos):
                s_idx = order[p]
                for src in (self.cut_sources[s_idx], self.rec_sources[s_idx]):
                    parsed = _parse_hf_pipe_source(src)
                    if parsed is not None:
                        keep.add(_get_hf_cache_path(cache_dir, parsed[0]))
            with window_lock:
                active_keep_paths.clear()
                active_keep_paths.update(keep)

        def _schedule_ahead(cur_pos: int) -> None:
            if executor is None:
                return
            _update_window_keep_paths(cur_pos)
            end_pos = min(len(order), cur_pos + eff_ahead + 1)
            for next_pos in range(cur_pos + 1, end_pos):
                if next_pos in pending:
                    continue
                s_idx = order[next_pos]
                pending[next_pos] = executor.submit(
                    _prefetch_hf_shard_to_cache,
                    self.cut_sources[s_idx],
                    self.rec_sources[s_idx],
                    cache_dir=cache_dir,
                    max_cache_bytes=max_cache_bytes,
                    min_free_bytes=min_free_bytes,
                    timeout=timeout,
                    max_retries=max_retries,
                    keep_paths_fn=_get_keep_paths,
                    stop_event=stop_event,
                )

        try:
            _log_hf(
                f"[HF Shar] Streaming {len(order)} shard(s) "
                f"(epoch={epoch_key}, seed={self.seed}, prefetch_ahead={eff_ahead}, shuffle={self.shuffle_shards})"
            )
            for pos, shard_idx in enumerate(order):
                _schedule_ahead(pos)
                shard_cuts = lhotse.CutSet.from_shar(
                    fields={
                        "cuts": [self.cut_sources[shard_idx]],
                        "recording": [self.rec_sources[shard_idx]],
                    },
                    split_for_dataloading=False,
                    shuffle_shards=False,
                    stateful_shuffle=False,
                    seed=self.seed,
                    slice_length=self.slice_length,
                )
                for cut in shard_cuts:
                    yield cut
                pending.pop(pos, None)
        finally:
            stop_event.set()
            in_flight = []
            for fut in pending.values():
                if not fut.cancel():
                    in_flight.append(fut)
            if in_flight:
                futures_wait(in_flight, timeout=2.0)
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
