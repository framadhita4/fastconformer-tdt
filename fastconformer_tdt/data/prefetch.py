"""Background threaded batch prefetcher to overlap HF Shar download and CPU processing with GPU training."""

import queue
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

_ERROR_SENTINEL = object()
_EOF_SENTINEL = object()


class BackgroundBatchPrefetcher:
    """Continuously pulls batches from `loader` on a daemon thread into a bounded CPU queue.

    Because PyTorch's `DataLoader` with `DynamicBucketingSampler` advances the sampler
    (and therefore Lhotse Shar shard reading / `pipe:` downloads) on the thread calling
    `next(data_iter)`, moving `next(data_iter)` onto a dedicated background thread keeps
    downloads, audio decoding, bucketing, and collation running while the GPU trains.

    The initial `iter(loader)` is created on the calling (main) thread so that `fork()`
    for `DataLoader` workers happens safely before the background thread starts.
    """

    def __init__(
        self,
        loader: Any,
        sampler: Optional[Any] = None,
        max_prefetch: int = 8,
        start_epoch: int = 0,
        on_epoch_start: Optional[Callable[[int], None]] = None,
    ) -> None:
        self._loader = loader
        self._sampler = sampler
        self._max_prefetch = max(1, int(max_prefetch))
        self._epoch = int(start_epoch)
        self._on_epoch_start = on_epoch_start
        self._queue: "queue.Queue[Tuple[int, Any]]" = queue.Queue(maxsize=self._max_prefetch)
        self._stop_event = threading.Event()
        self._closed = False

        # Build the first iterator on the main thread so multiprocessing workers fork safely.
        self._initial_iter = iter(loader)
        self._thread = threading.Thread(
            target=self._run,
            name="batch-prefetcher",
            daemon=True,
        )
        self._thread.start()

    def _put_item(self, item: Tuple[int, Any]) -> bool:
        while not self._stop_event.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _run(self) -> None:
        data_iter = self._initial_iter
        self._initial_iter = None
        cur_epoch = self._epoch
        consecutive_empty = 0
        try:
            while not self._stop_event.is_set():
                try:
                    batch = next(data_iter)
                    consecutive_empty = 0
                except StopIteration:
                    consecutive_empty += 1
                    if consecutive_empty >= 2:
                        self._put_item((cur_epoch, _EOF_SENTINEL))
                        return
                    cur_epoch += 1
                    if self._sampler is not None and hasattr(self._sampler, "set_epoch"):
                        self._sampler.set_epoch(cur_epoch)
                    if self._on_epoch_start is not None:
                        try:
                            self._on_epoch_start(cur_epoch)
                        except Exception:
                            pass
                    data_iter = iter(self._loader)
                    continue

                if not self._put_item((cur_epoch, batch)):
                    return
        except BaseException as exc:
            self._put_item((cur_epoch, (_ERROR_SENTINEL, exc)))
        finally:
            data_iter = None

    def next_batch(self) -> Tuple[int, Dict[str, Any], float]:
        """Return `(epoch, batch, wait_sec)` where `wait_sec` is time blocked waiting on the queue."""
        t0 = time.monotonic()
        epoch, payload = self._queue.get()
        wait_sec = time.monotonic() - t0
        if payload is _EOF_SENTINEL:
            raise StopIteration("BackgroundBatchPrefetcher source loader yielded no batches.")
        if isinstance(payload, tuple) and len(payload) == 2 and payload[0] is _ERROR_SENTINEL:
            raise payload[1]
        return epoch, payload, wait_sec

    def close(self, timeout: float = 5.0) -> None:
        """Signal the background thread to stop, drain the queue, and join cleanly."""
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._initial_iter = None

    def __enter__(self) -> "BackgroundBatchPrefetcher":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
