"""WebDataset tar shard streaming dataset and URL expansion utilities."""

import contextlib
import glob
import http.client
import json
import lzma
import os
import random
import tarfile
import time
import warnings
import zlib
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
from torch.utils.data import IterableDataset, get_worker_info

from fastconformer_tdt.augmentation.waveform import add_background_noise
from fastconformer_tdt.data.collate import collate_ctc_batch
from fastconformer_tdt.data.records import encode_utterance_text
from fastconformer_tdt.preprocessing.audio import AUDIO_EXT_SET, load_audio_bytes_mono
from fastconformer_tdt.preprocessing.text import is_ctc_length_valid

_STREAM_READ_ERRORS = (
    tarfile.TarError,
    EOFError,
    OSError,
    http.client.HTTPException,
    zlib.error,
    lzma.LZMAError,
)


def resolve_shard_urls(shard_spec: str) -> List[str]:
    """Expand a shard specification (glob, comma-separated list, or brace pattern) to paths/URLs."""
    spec = shard_spec.strip()
    if "," in spec:
        paths: List[str] = []
        for part in spec.split(","):
            paths.extend(resolve_shard_urls(part))
        return paths

    if "{" in spec and ".." in spec and "}" in spec:
        prefix, rest = spec.split("{", 1)
        rng_str, suffix = rest.split("}", 1)
        start_s, end_s = rng_str.split("..", 1)
        width = len(start_s)
        expanded = [f"{prefix}{i:0{width}d}{suffix}" for i in range(int(start_s), int(end_s) + 1)]
        if "://" in spec:
            return expanded
        return [p for p in expanded if os.path.exists(p)]

    if "://" in spec:
        return [spec]
    matched = sorted(glob.glob(spec))
    if matched:
        return matched
    return [spec] if os.path.exists(spec) else []


class _ResumableHTTPStream:
    """Sequential binary stream over HTTP/HTTPS that resumes via Range on mid-stream drops."""

    _NON_RETRYABLE_HTTP_CODES = frozenset({400, 401, 403, 404, 410})

    def __init__(self, uri: str, timeout: float = 60.0, max_retries: int = 5) -> None:
        self._uri = uri
        self._timeout = float(timeout)
        self._max_retries = max(0, int(max_retries))
        self._pos = 0
        self._total_size: Optional[int] = None
        self._closed = False
        self._resp = self._open_response(0)

    def _open_response(self, offset: int):
        import urllib.error
        import urllib.request

        headers = {"Range": f"bytes={offset}-"} if offset > 0 else {}
        req = urllib.request.Request(self._uri, headers=headers)
        try:
            resp = urllib.request.urlopen(req, timeout=self._timeout)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and offset > 0:
                return None
            raise

        if offset == 0:
            resp_headers = getattr(resp, "headers", None)
            raw_len = resp_headers.get("Content-Length") if resp_headers is not None else None
            if raw_len is not None and str(raw_len).strip().isdigit():
                self._total_size = int(str(raw_len).strip())
        elif getattr(resp, "status", None) == 200:
            remaining = offset
            while remaining > 0:
                discarded = resp.read(min(1024 * 1024, remaining))
                if not discarded:
                    resp.close()
                    raise EOFError(f"HTTP stream ended while fast-forwarding to byte {offset} for {self._uri}")
                remaining -= len(discarded)
        return resp

    def _close_resp(self) -> None:
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass
            self._resp = None

    def read(self, size: int = -1) -> bytes:
        import urllib.error

        if self._closed:
            return b""

        attempt = 0
        while True:
            if self._resp is None:
                try:
                    self._resp = self._open_response(self._pos)
                    if self._resp is None:
                        return b""
                except urllib.error.HTTPError as exc:
                    if exc.code in self._NON_RETRYABLE_HTTP_CODES or attempt >= self._max_retries:
                        raise
                    attempt += 1
                    time.sleep(min(0.5 * (2 ** (attempt - 1)), 8.0))
                    continue
                except (OSError, http.client.HTTPException, urllib.error.URLError):
                    if attempt >= self._max_retries:
                        raise
                    attempt += 1
                    time.sleep(min(0.5 * (2 ** (attempt - 1)), 8.0))
                    continue

            try:
                chunk = self._resp.read(size)
            except http.client.IncompleteRead as exc:
                self._close_resp()
                if exc.partial:
                    self._pos += len(exc.partial)
                    return exc.partial
                if attempt >= self._max_retries:
                    raise
                attempt += 1
                time.sleep(min(0.5 * (2 ** (attempt - 1)), 8.0))
                continue
            except (OSError, http.client.HTTPException, urllib.error.URLError):
                self._close_resp()
                if attempt >= self._max_retries:
                    raise
                attempt += 1
                time.sleep(min(0.5 * (2 ** (attempt - 1)), 8.0))
                continue

            if chunk:
                self._pos += len(chunk)
                return chunk

            if self._total_size is None or self._pos >= self._total_size:
                return b""

            self._close_resp()
            if attempt >= self._max_retries:
                raise EOFError(
                    f"HTTP stream interrupted at byte {self._pos}/{self._total_size} for {self._uri}"
                )
            attempt += 1
            time.sleep(min(0.5 * (2 ** (attempt - 1)), 8.0))

    def close(self) -> None:
        self._closed = True
        self._close_resp()


@contextlib.contextmanager
def open_binary_stream(uri: str, timeout: float = 60.0, max_retries: int = 5):
    """Open a local or HTTP/HTTPS binary file stream with Range resume on mid-stream drops."""
    if "://" in uri:
        stream = _ResumableHTTPStream(uri, timeout=timeout, max_retries=max_retries)
        try:
            yield stream
        finally:
            stream.close()
    else:
        with open(uri, "rb") as f:
            yield f


def iter_stream_lines(stream: Any, chunk_size: int = 1024 * 1024) -> Iterator[bytes]:
    """Yield newline-stripped lines (`bytes`) from a binary `.read(n)` stream."""
    rem = b""
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            if rem:
                yield rem.rstrip(b"\r\n")
            return
        data = rem + chunk
        lines = data.split(b"\n")
        rem = lines.pop()
        for line in lines:
            yield line.rstrip(b"\r")


def fetch_byte_range(
    uri: str,
    start: int,
    end: int,
    timeout: float = 60.0,
    max_retries: int = 5,
) -> bytes:
    """Fetch inclusive byte range `[start, end]` from a local file or HTTP/HTTPS URI with retries."""
    if start < 0 or end < start:
        raise ValueError(f"Invalid byte range [{start}, {end}]")

    if "://" not in uri:
        with open(uri, "rb") as f:
            f.seek(start)
            return f.read(end - start + 1)

    import urllib.error
    import urllib.request

    cur = start
    chunks: List[bytes] = []
    attempt = 0

    while cur <= end:
        req = urllib.request.Request(uri, headers={"Range": f"bytes={cur}-{end}"})
        try:
            resp = urllib.request.urlopen(req, timeout=float(timeout))
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                break
            if exc.code in _ResumableHTTPStream._NON_RETRYABLE_HTTP_CODES or attempt >= max_retries:
                raise
            attempt += 1
            time.sleep(min(0.5 * (2 ** (attempt - 1)), 8.0))
            continue
        except (OSError, http.client.HTTPException, urllib.error.URLError):
            if attempt >= max_retries:
                raise
            attempt += 1
            time.sleep(min(0.5 * (2 ** (attempt - 1)), 8.0))
            continue

        resp_headers = getattr(resp, "headers", None)
        raw_len = resp_headers.get("Content-Length") if resp_headers is not None else None
        expected_len = int(str(raw_len).strip()) if (raw_len is not None and str(raw_len).strip().isdigit()) else None
        if getattr(resp, "status", None) == 200 and cur > 0:
            resp.close()
            raise OSError(f"HTTP server ignored Range header at byte {cur} for {uri}")

        read_this_resp = 0
        try:
            while cur <= end:
                want = min(262144, end - cur + 1)
                part = resp.read(want)
                if not part:
                    break
                chunks.append(part)
                cur += len(part)
                read_this_resp += len(part)
        except http.client.IncompleteRead as exc:
            if exc.partial:
                take = exc.partial[: end - cur + 1]
                chunks.append(take)
                cur += len(take)
                read_this_resp += len(take)
            if cur <= end:
                if attempt >= max_retries:
                    raise
                attempt += 1
                time.sleep(min(0.5 * (2 ** (attempt - 1)), 8.0))
                continue
        except (OSError, http.client.HTTPException, urllib.error.URLError):
            if attempt >= max_retries:
                raise
            attempt += 1
            time.sleep(min(0.5 * (2 ** (attempt - 1)), 8.0))
            continue
        finally:
            try:
                resp.close()
            except Exception:
                pass

        if cur > end:
            break
        if expected_len is None or read_this_resp >= expected_len:
            break
        if attempt >= max_retries:
            raise EOFError(f"HTTP range stream interrupted at byte {cur}/{end} for {uri}")
        attempt += 1
        time.sleep(min(0.5 * (2 ** (attempt - 1)), 8.0))

    return b"".join(chunks)


@contextlib.contextmanager
def open_tar_stream(uri: str):
    """Open a local or HTTP/HTTPS `.tar` stream safely as a context manager."""
    if "://" in uri:
        stream = _ResumableHTTPStream(uri, timeout=60.0)
        try:
            with tarfile.open(fileobj=stream, mode="r|*") as tf:
                yield tf
        finally:
            stream.close()
    else:
        with tarfile.open(uri, mode="r|*") as tf:
            yield tf


def _flush_bucketed_batches(
    pool: List[Tuple[float, Dict[str, object]]],
    max_batch_duration_sec: float,
    rng: random.Random,
) -> Iterator[Dict[str, object]]:
    pool.sort(key=lambda x: x[0])
    batches: List[List[Dict[str, object]]] = []
    cur: List[Dict[str, object]] = []
    cur_max = 0.0
    for dur, item in pool:
        cand_max = max(cur_max, dur)
        if cur and (len(cur) + 1) * cand_max > max_batch_duration_sec:
            batches.append(cur)
            cur = [item]
            cur_max = dur
        else:
            cur.append(item)
            cur_max = cand_max
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    for b in batches:
        yield collate_ctc_batch(b)


def _iter_shuffle_bucketed_batches(
    sample_iter: Iterator[Tuple[float, Dict[str, object]]],
    shuffle_buffer_size: int,
    bucket_pool_size: int,
    max_batch_duration_sec: float,
    rng: random.Random,
    return_raw_items: bool = False,
) -> Iterator[Any]:
    shuffle_buf: List[Tuple[float, Dict[str, object]]] = []
    bucket_pool: List[Tuple[float, Dict[str, object]]] = []

    for sample in sample_iter:
        shuffle_buf.append(sample)
        if len(shuffle_buf) < shuffle_buffer_size:
            continue
        pop_idx = rng.randrange(len(shuffle_buf))
        chosen = shuffle_buf.pop(pop_idx)
        if return_raw_items:
            yield chosen[1]
            continue
        bucket_pool.append(chosen)
        if len(bucket_pool) >= bucket_pool_size:
            yield from _flush_bucketed_batches(bucket_pool, max_batch_duration_sec, rng)
            bucket_pool.clear()

    rng.shuffle(shuffle_buf)
    if return_raw_items:
        for _, item in shuffle_buf:
            yield item
    else:
        bucket_pool.extend(shuffle_buf)
        if bucket_pool:
            yield from _flush_bucketed_batches(bucket_pool, max_batch_duration_sec, rng)


class WebDatasetTarStreamDataset(IterableDataset):
    """Stream WebDataset `.tar` shards into shuffle-buffered, duration-bucketed CTC batches."""

    def __init__(
        self,
        shard_urls: str,
        sample_rate: int = 16000,
        max_batch_duration_sec: float = 150.0,
        min_duration_sec: float = 0.5,
        max_duration_sec: float = 25.0,
        filter_ctc_invalid: bool = True,
        frame_rate_hz: float = 12.5,
        max_ctc_length_ratio: float = 0.75,
        tokenizer: Optional[Any] = None,
        shuffle_buffer_size: int = 1000,
        bucket_pool_size: int = 512,
        noise_prob: float = 0.0,
        noise_snr_range: Tuple[float, float] = (-5.0, 20.0),
        seed: int = 0,
        rank: int = 0,
        world_size: int = 1,
        infinite: bool = False,
        return_raw_items: bool = False,
        text_mode: str = "lowercase",
        numbers_to_words: Optional[bool] = None,
    ) -> None:
        self.shards = resolve_shard_urls(shard_urls)
        if not self.shards:
            raise FileNotFoundError(f"No tar shards matched: {shard_urls}")
        self.sample_rate = sample_rate
        self.max_batch_duration_sec = max_batch_duration_sec
        self.min_duration_sec = min_duration_sec
        self.max_duration_sec = max_duration_sec
        self.filter_ctc_invalid = filter_ctc_invalid
        self.frame_rate_hz = frame_rate_hz
        self.max_ctc_length_ratio = max_ctc_length_ratio
        self.tokenizer = tokenizer
        self.shuffle_buffer_size = max(1, shuffle_buffer_size)
        self.bucket_pool_size = max(1, bucket_pool_size)
        self.noise_prob = noise_prob
        self.noise_snr_range = noise_snr_range
        self.seed = seed
        self.rank = rank
        self.world_size = max(1, world_size)
        self.infinite = infinite
        self.return_raw_items = return_raw_items
        self.text_mode = text_mode
        self.numbers_to_words = numbers_to_words
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def state_dict(self) -> Dict[str, int]:
        return {"epoch": self.epoch, "seed": self.seed}

    def load_state_dict(self, state_dict: Dict[str, int]) -> None:
        self.epoch = int(state_dict.get("epoch", 0))

    def _iter_shard_samples(self, shard_list: List[str], rng: random.Random) -> Iterator[Tuple[float, Dict[str, object]]]:
        yielded_total = 0
        last_error: Optional[Exception] = None
        last_failed_uri: Optional[str] = None

        for shard_uri in shard_list:
            is_remote = "://" in shard_uri
            max_attempts = 3 if is_remote else 1

            for attempt in range(max_attempts):
                grouped: Dict[str, Dict[str, bytes]] = {}
                yielded_in_shard = 0
                try:
                    with open_tar_stream(shard_uri) as tf:
                        for member in tf:
                            if not member.isfile():
                                continue
                            fobj = tf.extractfile(member)
                            if fobj is None:
                                continue
                            data = fobj.read()
                            stem, ext = os.path.splitext(member.name)
                            ext = ext.lower()
                            bucket = grouped.setdefault(stem, {})
                            bucket[ext] = data

                            audio_ext = next((e for e in AUDIO_EXT_SET if e in bucket), None)
                            meta_ext = ".json" if ".json" in bucket else (".txt" if ".txt" in bucket else None)
                            if audio_ext is not None and meta_ext is not None:
                                sample_files = grouped.pop(stem)
                                try:
                                    parsed = self._parse_sample(
                                        sample_files,
                                        audio_ext,
                                        meta_ext,
                                        rng,
                                        sample_id=os.path.basename(stem),
                                    )
                                except Exception as exc:
                                    warnings.warn(
                                        f"Skipping corrupt sample '{stem}' in shard '{shard_uri}': {exc}",
                                        RuntimeWarning,
                                        stacklevel=2,
                                    )
                                    continue
                                if parsed is not None:
                                    yielded_in_shard += 1
                                    yielded_total += 1
                                    yield parsed
                    break
                except _STREAM_READ_ERRORS as exc:
                    last_error = exc
                    last_failed_uri = shard_uri
                    if is_remote and yielded_in_shard == 0 and attempt + 1 < max_attempts:
                        time.sleep(min(2.0 ** attempt, 5.0))
                        continue
                    warnings.warn(
                        f"Truncated or unreadable tar shard '{shard_uri}' "
                        f"(yielded {yielded_in_shard} sample(s) before error: {exc}); skipping remainder.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    break

        if yielded_total == 0 and last_error is not None:
            raise RuntimeError(
                f"Failed to read any valid samples from {len(shard_list)} shard(s); "
                f"last error on '{last_failed_uri}': {last_error}"
            ) from last_error

    def _parse_sample(
        self,
        sample_files: Dict[str, bytes],
        audio_ext: str,
        meta_ext: str,
        rng: random.Random,
        sample_id: Optional[str] = None,
    ) -> Optional[Tuple[float, Dict[str, object]]]:
        if meta_ext == ".json":
            meta = json.loads(sample_files[".json"].decode("utf-8"))
        else:
            meta = {"text": sample_files[".txt"].decode("utf-8")}

        wav = load_audio_bytes_mono(sample_files[audio_ext], target_sr=self.sample_rate)
        dur = float(meta.get("duration", wav.shape[0] / float(self.sample_rate)))
        if dur < self.min_duration_sec or dur > self.max_duration_sec:
            return None

        encoded = encode_utterance_text(
            meta.get("text"),
            precomputed_token_ids=meta.get("token_ids"),
            tokenizer=self.tokenizer,
            text_mode=self.text_mode,
            numbers_to_words=self.numbers_to_words,
        )
        if encoded is None:
            return None
        text, token_ids = encoded

        if self.filter_ctc_invalid and not is_ctc_length_valid(
            dur,
            token_ids,
            frame_rate_hz=self.frame_rate_hz,
            max_length_ratio=self.max_ctc_length_ratio,
        ):
            return None

        if self.noise_prob > 0.0 and rng.random() < self.noise_prob:
            wav = add_background_noise(wav, snr_range=self.noise_snr_range)

        item: Dict[str, object] = {
            "waveform": wav,
            "tokens": torch.tensor(token_ids, dtype=torch.long),
        }
        if text is not None:
            item["text"] = text
        return dur, item

    def __iter__(self) -> Iterator[Any]:
        worker = get_worker_info()
        worker_id = worker.id if worker is not None else 0
        num_workers = worker.num_workers if worker is not None else 1

        total_consumers = self.world_size * num_workers
        consumer_idx = self.rank * num_workers + worker_id

        epoch = self.epoch
        while True:
            rng = random.Random(self.seed + epoch * 10007 + consumer_idx)
            shards = list(self.shards)
            rng.shuffle(shards)
            my_shards = shards[consumer_idx::total_consumers]
            if not my_shards:
                my_shards = shards[:1]

            yielded_in_epoch = False
            for batch in _iter_shuffle_bucketed_batches(
                self._iter_shard_samples(my_shards, rng),
                shuffle_buffer_size=self.shuffle_buffer_size,
                bucket_pool_size=self.bucket_pool_size,
                max_batch_duration_sec=self.max_batch_duration_sec,
                rng=rng,
                return_raw_items=self.return_raw_items,
            ):
                yielded_in_epoch = True
                yield batch

            if not self.infinite or not yielded_in_epoch:
                break
            epoch += 1
