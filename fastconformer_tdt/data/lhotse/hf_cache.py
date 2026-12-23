"""Rolling disk cache, fast HF Hub downloads, and stdout pipe streaming."""

import gzip
import hashlib
import io
import os
import posixpath
import shutil
import sys
import tempfile
import threading
import time
import urllib.parse
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from fastconformer_tdt.data.lhotse.common import (
    _is_hf_shar_quiet,
    _suppress_hf_hub_output,
)
from fastconformer_tdt.data.lhotse.hf_stream import (
    _HF_STREAM_CHUNK_BYTES,
    _ResumableHTTPStream,
    _get_hf_auth_headers,
)

_DEFAULT_HF_SHAR_CACHE_MAX_GB = 9.0
_DEFAULT_HF_SHAR_MIN_FREE_GB = 2.0


def _is_hf_shar_dl_log_enabled() -> bool:
    """Return True when HF Shar download/cache progress logs should be printed to stderr."""
    return os.environ.get("TURBOCTC_HF_SHAR_DL_LOG", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _log_hf(msg: str) -> None:
    """Print HF Shar status line to stderr so `pipe:` stdout streams stay binary-clean."""
    if _is_hf_shar_dl_log_enabled():
        print(msg, file=sys.stderr, flush=True)


def _format_mb(num_bytes: Optional[int]) -> str:
    if num_bytes is None:
        return "?"
    return f"{num_bytes / (1024.0 * 1024.0):.1f} MB"


def _sanitize_cache_basename(url: str) -> str:
    path_part = urllib.parse.urlparse(url).path
    base = posixpath.basename(path_part) or "shard.bin"
    safe = "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in base)
    return safe[:120] or "shard.bin"


def _get_hf_cache_path(cache_dir: str, url: str) -> str:
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:20]
    return os.path.join(cache_dir, f"{digest}_{_sanitize_cache_basename(url)}")


def _get_hf_shar_cache_settings() -> Tuple[bool, str, int, int, float, int]:
    """Read HF Shar cache & HTTP stream settings from environment variables."""
    timeout = float(os.environ.get("TURBOCTC_HF_STREAM_TIMEOUT", "120"))
    max_retries = int(os.environ.get("TURBOCTC_HF_STREAM_MAX_RETRIES", "12"))
    use_cache = os.environ.get("TURBOCTC_HF_SHAR_CACHE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    cache_dir = os.environ.get("TURBOCTC_HF_SHAR_CACHE_DIR") or os.path.join(
        tempfile.gettempdir(), "fastcomformer_tdt_hf_shar_cache"
    )
    max_cache_bytes = int(
        float(os.environ.get("TURBOCTC_HF_SHAR_CACHE_MAX_GB", str(_DEFAULT_HF_SHAR_CACHE_MAX_GB)))
        * (1024 ** 3)
    )
    min_free_bytes = int(
        float(os.environ.get("TURBOCTC_HF_SHAR_MIN_FREE_GB", str(_DEFAULT_HF_SHAR_MIN_FREE_GB)))
        * (1024 ** 3)
    )
    return use_cache, cache_dir, max_cache_bytes, min_free_bytes, timeout, max_retries


def _evict_hf_cache(
    cache_dir: str,
    *,
    max_cache_bytes: int,
    min_free_bytes: int,
    needed_bytes: int,
    keep_paths: Set[str],
) -> int:
    """Evict least-recently-used completed HF Shar cache files to honor size & free-disk budgets."""
    if not os.path.isdir(cache_dir):
        return 0

    completed: List[Tuple[float, int, str]] = []
    stale_parts: List[Tuple[float, int, str]] = []
    total_cached = 0
    for name in os.listdir(cache_dir):
        full = os.path.join(cache_dir, name)
        if full in keep_paths or name.endswith(".lock"):
            continue
        try:
            st = os.stat(full)
        except OSError:
            continue
        if not os.path.isfile(full):
            continue
        if name.endswith(".part"):
            stale_parts.append((st.st_mtime, st.st_size, full))
            total_cached += st.st_size
        else:
            # Prefer evicting large .tar shards before tiny .jsonl.gz cut manifests.
            priority = 0 if ".tar" in name else 1
            completed.append((priority * 1e12 + st.st_mtime, st.st_size, full))
            total_cached += st.st_size

    completed.sort(key=lambda item: item[0])
    for _, fsize, fpath in completed:
        try:
            free_now = shutil.disk_usage(cache_dir).free
        except OSError:
            free_now = min_free_bytes + needed_bytes
        if (total_cached + needed_bytes <= max_cache_bytes) and (
            free_now >= min_free_bytes + needed_bytes
        ):
            return total_cached
        try:
            os.unlink(fpath)
            total_cached = max(0, total_cached - fsize)
            _log_hf(f"[HF Shar] Evicted cached shard {os.path.basename(fpath)} ({_format_mb(fsize)})")
        except OSError:
            pass

    # If space is still needed, remove stale unlocked `.part` files from prior crashed runs.
    stale_parts.sort(key=lambda item: item[0])
    for _, fsize, fpath in stale_parts:
        try:
            free_now = shutil.disk_usage(cache_dir).free
        except OSError:
            free_now = min_free_bytes + needed_bytes
        if (total_cached + needed_bytes <= max_cache_bytes) and (
            free_now >= min_free_bytes + needed_bytes
        ):
            return total_cached
        lock_for_part = fpath[: -len(".part")] + ".lock"
        if fcntl is not None:
            try:
                with open(lock_for_part, "a+", encoding="utf-8") as lfh:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    os.unlink(fpath)
                    total_cached = max(0, total_cached - fsize)
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
            except OSError:
                continue
        else:
            try:
                os.unlink(fpath)
                total_cached = max(0, total_cached - fsize)
            except OSError:
                pass
    return total_cached


def _should_use_hf_hub_fast_download() -> bool:
    """Return True when `hf_xet` or `hf_transfer` is active to bypass flaky HTTP CAS bridges."""
    if os.environ.get("TURBOCTC_HF_DISABLE_HUB_FAST_DL", "").strip().lower() in ("1", "true", "yes"):
        return False
    if os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "").strip().lower() in ("1", "true", "yes"):
        try:
            import hf_transfer  # noqa: F401

            return True
        except ImportError:
            pass
    try:
        from huggingface_hub.file_download import is_xet_available

        return bool(is_xet_available())
    except Exception:
        try:
            import hf_xet  # noqa: F401

            return True
        except ImportError:
            return False


def _try_hf_hub_download_to_cache(
    *,
    hf_repo: str,
    hf_file: str,
    hf_revision: str,
    cache_dir: str,
    cached_path: str,
    max_cache_bytes: int,
    min_free_bytes: int,
    keep_paths: Set[str],
    skip_if_cache_full: bool = False,
) -> bool:
    """Download via `hf_hub_download` (`xet_get`/`hf_transfer`) into `cached_path`, returning True on success."""
    if not _should_use_hf_hub_fast_download():
        return False
    _suppress_hf_hub_output()
    try:
        import huggingface_hub as hf_hub
    except ImportError:
        return False
    _suppress_hf_hub_output(hf_hub)

    staging_dir = os.path.join(cache_dir, f".stage_{posixpath.basename(cached_path)}")
    try:
        expected_size: Optional[int] = None
        try:
            url = hf_hub.hf_hub_url(
                repo_id=hf_repo,
                filename=hf_file,
                repo_type="dataset",
                revision=hf_revision or "main",
            )
            meta = hf_hub.get_hf_file_metadata(url)
            if getattr(meta, "size", None) is not None:
                expected_size = int(meta.size)
        except Exception:
            expected_size = None

        if expected_size is not None and expected_size > max_cache_bytes:
            return False
        needed = expected_size if expected_size is not None else min(max_cache_bytes, int(1.8 * (1024 ** 3)))
        remaining_cached = _evict_hf_cache(
            cache_dir,
            max_cache_bytes=max_cache_bytes,
            min_free_bytes=min_free_bytes,
            needed_bytes=needed,
            keep_paths=keep_paths | {staging_dir},
        )
        if skip_if_cache_full and (remaining_cached + needed > max_cache_bytes):
            return False
        try:
            free_bytes = shutil.disk_usage(cache_dir).free
        except OSError:
            free_bytes = min_free_bytes + needed
        if free_bytes < min_free_bytes + needed:
            return False

        shutil.rmtree(staging_dir, ignore_errors=True)
        os.makedirs(staging_dir, exist_ok=True)
        label = f"{hf_repo}/{hf_file}"
        _log_hf(f"[HF Shar] Downloading {label} ({_format_mb(expected_size)}) via HF Hub...")
        t_start = time.monotonic()
        downloaded = hf_hub.hf_hub_download(
            repo_id=hf_repo,
            filename=hf_file,
            repo_type="dataset",
            revision=hf_revision or "main",
            local_dir=staging_dir,
            cache_dir=staging_dir,
        )
        if not downloaded or not os.path.isfile(downloaded):
            return False
        os.replace(downloaded, cached_path)
        try:
            os.utime(cached_path, None)
        except OSError:
            pass
        elapsed = max(1e-3, time.monotonic() - t_start)
        size_bytes = os.path.getsize(cached_path)
        speed_mbs = (size_bytes / (1024.0 * 1024.0)) / elapsed
        _log_hf(
            f"[HF Shar] Downloaded {label} "
            f"({_format_mb(size_bytes)} in {elapsed:.1f}s, {speed_mbs:.1f} MB/s) [hf_hub]"
        )
        return True
    except Exception as exc:
        _log_hf(
            f"[HF Shar] Fast HF Hub download failed for {hf_repo}/{hf_file} ({exc!r}); "
            f"falling back to Range-resumed HTTP stream..."
        )
        return False
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def _download_or_open_cached_hf_url(
    url: str,
    headers: Dict[str, str],
    *,
    cache_dir: str,
    max_cache_bytes: int,
    min_free_bytes: int,
    timeout: float,
    max_retries: int,
    opener_fn: Optional[Callable[[str, Dict[str, str], int, float], Any]] = None,
    hf_repo: Optional[str] = None,
    hf_file: Optional[str] = None,
    hf_revision: str = "main",
    extra_keep_paths: Optional[Set[str]] = None,
    stop_event: Optional[threading.Event] = None,
    skip_if_cache_full: bool = False,
) -> Optional[Any]:
    """Download `url` with `hf_xet` or `Range` resume into a file-locked rolling cache and return an open binary handle, or `None` if disk budget is insufficient."""
    if stop_event is not None and stop_event.is_set():
        return None
    os.makedirs(cache_dir, exist_ok=True)
    cached_path = _get_hf_cache_path(cache_dir, url)
    part_path = f"{cached_path}.part"
    lock_path = f"{cached_path}.lock"
    keep_paths = {part_path, cached_path} | (extra_keep_paths or set())
    label = f"{hf_repo}/{hf_file}" if (hf_repo and hf_file) else _sanitize_cache_basename(url)

    # Fast lock-free check when another rank/worker already completed this shard.
    if os.path.exists(cached_path):
        try:
            os.utime(cached_path, None)
            fh = open(cached_path, "rb")
            _log_hf(f"[HF Shar] Cache hit: {label} ({_format_mb(os.path.getsize(cached_path))})")
            return fh
        except OSError:
            pass

    lock_fh = open(lock_path, "a+", encoding="utf-8")
    try:
        if fcntl is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)

        if stop_event is not None and stop_event.is_set():
            return None

        if os.path.exists(cached_path):
            try:
                os.utime(cached_path, None)
                fh = open(cached_path, "rb")
                _log_hf(f"[HF Shar] Cache hit: {label} ({_format_mb(os.path.getsize(cached_path))})")
                return fh
            except OSError:
                pass

        if hf_repo and hf_file and opener_fn is None:
            if _try_hf_hub_download_to_cache(
                hf_repo=hf_repo,
                hf_file=hf_file,
                hf_revision=hf_revision,
                cache_dir=cache_dir,
                cached_path=cached_path,
                max_cache_bytes=max_cache_bytes,
                min_free_bytes=min_free_bytes,
                keep_paths=keep_paths,
                skip_if_cache_full=skip_if_cache_full,
            ):
                return open(cached_path, "rb")

        if stop_event is not None and stop_event.is_set():
            return None

        existing_bytes = os.path.getsize(part_path) if os.path.exists(part_path) else 0
        sleep_fn = (lambda d: stop_event.wait(d)) if stop_event is not None else time.sleep
        stream = _ResumableHTTPStream(
            url=url,
            headers=headers,
            start_offset=existing_bytes,
            timeout=timeout,
            max_retries=max_retries,
            opener_fn=opener_fn,
            sleep_fn=sleep_fn,
            stop_event=stop_event,
        )
        try:
            total_size = stream.total_size
            needed = max(0, (total_size - existing_bytes) if total_size is not None else 0)
            if total_size is not None and total_size > max_cache_bytes:
                return None
            remaining_cached = _evict_hf_cache(
                cache_dir,
                max_cache_bytes=max_cache_bytes,
                min_free_bytes=min_free_bytes,
                needed_bytes=needed,
                keep_paths=keep_paths,
            )
            if skip_if_cache_full and (remaining_cached + needed > max_cache_bytes):
                _log_hf(
                    f"[HF Shar] Skipping cache for {label} "
                    f"(cache budget full: {_format_mb(remaining_cached)} + {_format_mb(needed)})"
                )
                return None
            try:
                free_bytes = shutil.disk_usage(cache_dir).free
            except OSError:
                free_bytes = min_free_bytes + needed
            if free_bytes < min_free_bytes + needed:
                _log_hf(
                    f"[HF Shar] Skipping cache for {label} "
                    f"(low disk free: {_format_mb(free_bytes)} < {_format_mb(min_free_bytes + needed)})"
                )
                return None

            # If stream offset was reset (e.g. 416 recovery), rewrite part_path from byte 0.
            mode = "ab" if (existing_bytes > 0 and stream.offset == existing_bytes) else "wb"
            resume_note = (
                f", resume={_format_mb(existing_bytes)}"
                if (existing_bytes > 0 and mode == "ab")
                else ""
            )
            _log_hf(
                f"[HF Shar] Downloading {label} ({_format_mb(total_size)}{resume_note}) via HTTP..."
            )
            t_start = time.monotonic()
            downloaded_bytes = 0
            aborted = False
            with open(part_path, mode) as out_f:
                while True:
                    if stop_event is not None and stop_event.is_set():
                        aborted = True
                        break
                    chunk = stream.read(_HF_STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded_bytes += len(chunk)
                out_f.flush()
                os.fsync(out_f.fileno())
            if aborted or (stop_event is not None and stop_event.is_set()):
                _log_hf(f"[HF Shar] Download aborted for {label}")
                return None
        finally:
            stream.close()

        os.replace(part_path, cached_path)
        try:
            os.utime(cached_path, None)
        except OSError:
            pass
        elapsed = max(1e-3, time.monotonic() - t_start)
        final_bytes = os.path.getsize(cached_path)
        speed_mbs = (downloaded_bytes / (1024.0 * 1024.0)) / elapsed
        _log_hf(
            f"[HF Shar] Downloaded {label} "
            f"({_format_mb(final_bytes)} in {elapsed:.1f}s, {speed_mbs:.1f} MB/s) [http]"
        )
        return open(cached_path, "rb")
    finally:
        if fcntl is not None:
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        lock_fh.close()


def _stream_hf_url_to_stdout(
    url: str,
    *,
    opener_fn: Optional[Callable[[str, Dict[str, str], int, float], Any]] = None,
    hf_repo: Optional[str] = None,
    hf_file: Optional[str] = None,
    hf_revision: str = "main",
) -> None:
    """Stream a Hugging Face Hub URL to stdout with `hf_xet`/`Range` resume and bounded shard caching."""
    _suppress_hf_hub_output()
    headers = _get_hf_auth_headers()
    is_gzip = url.split("?", 1)[0].endswith(".gz")
    use_cache, cache_dir, max_cache_bytes, min_free_bytes, timeout, max_retries = (
        _get_hf_shar_cache_settings()
    )

    cached_fh = None
    if use_cache:
        try:
            cached_fh = _download_or_open_cached_hf_url(
                url,
                headers,
                cache_dir=cache_dir,
                max_cache_bytes=max_cache_bytes,
                min_free_bytes=min_free_bytes,
                timeout=timeout,
                max_retries=max_retries,
                opener_fn=opener_fn,
                hf_repo=hf_repo,
                hf_file=hf_file,
                hf_revision=hf_revision,
            )
        except OSError:
            cached_fh = None

    if cached_fh is None:
        label = f"{hf_repo}/{hf_file}" if (hf_repo and hf_file) else _sanitize_cache_basename(url)
        _log_hf(f"[HF Shar] Streaming {label} directly over HTTP (no cache)...")

    raw_source: Any = (
        cached_fh
        if cached_fh is not None
        else io.BufferedReader(
            _ResumableHTTPStream(
                url=url,
                headers=headers,
                start_offset=0,
                timeout=timeout,
                max_retries=max_retries,
                opener_fn=opener_fn,
            ),
            buffer_size=_HF_STREAM_CHUNK_BYTES,
        )
    )
    out = sys.stdout.buffer
    try:
        stream = gzip.GzipFile(fileobj=raw_source) if is_gzip else raw_source
        try:
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                out.write(chunk)
            out.flush()
        finally:
            if stream is not raw_source:
                stream.close()
    except BrokenPipeError:
        return
    finally:
        try:
            raw_source.close()
        except Exception:
            pass
