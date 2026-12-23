"""Resumable HTTP Range streaming and cross-host safe redirect handling for HF Shar."""

import http.client
import io
import os
import random
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Optional, Tuple

from fastconformer_tdt.data.lhotse.common import _is_hf_shar_quiet

_RETRYABLE_HTTP_CODES = frozenset({408, 425, 429, 500, 502, 503, 504})
_HF_STREAM_CHUNK_BYTES = 262144


class _CrossHostSafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Preserve `Range` across 30x redirects while stripping `Authorization` on cross-host hops."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_host = urllib.parse.urlparse(req.full_url).netloc
        new_host = urllib.parse.urlparse(new_req.full_url).netloc
        if old_host != new_host:
            for hdr_key in list(new_req.headers.keys()):
                if hdr_key.lower() == "authorization":
                    del new_req.headers[hdr_key]
            for hdr_key in list(new_req.unredirected_hdrs.keys()):
                if hdr_key.lower() == "authorization":
                    del new_req.unredirected_hdrs[hdr_key]
        return new_req


def _get_hf_auth_headers() -> Dict[str, str]:
    headers: Dict[str, str] = {}
    token: Optional[str] = None
    try:
        from huggingface_hub import get_token

        token = get_token()
    except Exception:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _parse_content_range(header_val: Optional[str]) -> Tuple[Optional[int], Optional[int]]:
    """Parse HTTP `Content-Range` (`bytes start-end/total` or `bytes */total`)."""
    if not header_val:
        return None, None
    val = header_val.strip()
    if not val.lower().startswith("bytes "):
        return None, None
    spec = val[6:].strip()
    if "/" not in spec:
        return None, None
    range_part, total_part = spec.split("/", 1)
    total: Optional[int] = None if total_part.strip() == "*" else int(total_part.strip())
    if range_part.strip() == "*":
        return None, total
    start_s = range_part.split("-", 1)[0].strip()
    return (int(start_s) if start_s else None), total


def _parse_retry_after_sec(headers: Any) -> Optional[float]:
    """Parse numeric HTTP `Retry-After` header (seconds), clamped to `[1.0, 60.0]`."""
    if not headers:
        return None
    raw = headers.get("Retry-After")
    if raw is None:
        return None
    try:
        val = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return max(1.0, min(60.0, val))


def _is_retryable_stream_error(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in _RETRYABLE_HTTP_CODES
    if isinstance(exc, (FileNotFoundError, PermissionError, BrokenPipeError)):
        return False
    return isinstance(
        exc,
        (
            http.client.HTTPException,
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            ssl.SSLError,
            OSError,
        ),
    )


def _open_hf_url(
    url: str,
    headers: Dict[str, str],
    offset: int = 0,
    timeout: float = 120.0,
) -> Any:
    req_headers = dict(headers)
    req_headers.setdefault("Accept-Encoding", "identity")
    req_headers.setdefault("User-Agent", "fastcomformer-tdt/1.0")
    if offset > 0:
        req_headers["Range"] = f"bytes={offset}-"
    req = urllib.request.Request(url, headers=req_headers)
    opener = urllib.request.build_opener(_CrossHostSafeRedirectHandler())
    return opener.open(req, timeout=timeout)


class _ResumableHTTPStream(io.RawIOBase):
    """Seek-free HTTP stream that transparently retries and resumes via `Range` on mid-transfer drops."""

    def __init__(
        self,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        start_offset: int = 0,
        timeout: float = 120.0,
        max_retries: int = 12,
        backoff_base_sec: float = 1.5,
        opener_fn: Optional[Callable[[str, Dict[str, str], int, float], Any]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        stop_event: Optional[threading.Event] = None,
    ) -> None:
        super().__init__()
        self.url = url
        self.headers = dict(headers or {})
        self.offset = max(0, int(start_offset))
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_sec = float(backoff_base_sec)
        self._opener_fn = opener_fn or _open_hf_url
        self._sleep_fn = sleep_fn
        self._stop_event = stop_event
        self._resp: Any = None
        self.total_size: Optional[int] = None
        self._eof = False
        self._open_from_offset(initial=True)

    def readable(self) -> bool:
        return True

    def _close_resp(self) -> None:
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass
            self._resp = None

    def _discard_bytes(self, resp: Any, count: int) -> None:
        remaining = count
        while remaining > 0:
            chunk = resp.read(min(_HF_STREAM_CHUNK_BYTES, remaining))
            if not chunk:
                raise http.client.IncompleteRead(b"", remaining)
            remaining -= len(chunk)

    def _open_from_offset(self, initial: bool = False) -> None:
        for attempt in range(self.max_retries + 1):
            if self._stop_event is not None and self._stop_event.is_set():
                raise InterruptedError("HF stream aborted by stop_event")
            try:
                resp = self._opener_fn(self.url, self.headers, self.offset, self.timeout)
                status = getattr(resp, "status", None) or getattr(resp, "code", 200)
                resp_headers = getattr(resp, "headers", None)
                content_range = resp_headers.get("Content-Range") if resp_headers else None
                content_len = resp_headers.get("Content-Length") if resp_headers else None

                if status == 206:
                    range_start, range_total = _parse_content_range(content_range)
                    if range_total is not None:
                        self.total_size = range_total
                    elif content_len is not None and self.total_size is None:
                        self.total_size = self.offset + int(content_len)
                    if range_start is not None and range_start < self.offset:
                        self._discard_bytes(resp, self.offset - range_start)
                    elif range_start is not None and range_start > self.offset:
                        resp.close()
                        raise http.client.HTTPException(
                            f"Unexpected Content-Range start {range_start} > {self.offset}"
                        )
                else:
                    if content_len is not None and self.total_size is None:
                        self.total_size = int(content_len)
                    if self.offset > 0:
                        self._discard_bytes(resp, self.offset)

                self._resp = resp
                return
            except urllib.error.HTTPError as exc:
                if exc.code == 416 and self.offset > 0:
                    cr = exc.headers.get("Content-Range") if exc.headers else None
                    _, range_total = _parse_content_range(cr)
                    if range_total is not None and self.offset == range_total:
                        self.total_size = range_total
                        self._eof = True
                        self._resp = None
                        return
                    # Oversized/stale partial offset; restart cleanly from byte 0.
                    self.offset = 0
                    continue
                if not _is_retryable_stream_error(exc) or attempt >= self.max_retries:
                    raise
                retry_after = _parse_retry_after_sec(exc.headers) if exc.code in (429, 503) else None
                delay = (
                    retry_after
                    if retry_after is not None
                    else min(30.0, self.backoff_base_sec * (2.0 ** min(attempt, 5))) + random.uniform(0.0, 0.4)
                )
                if not _is_hf_shar_quiet():
                    print(
                        f"[HF Shar] HTTP {exc.code} at offset={self.offset}; retrying in {delay:.1f}s "
                        f"({attempt + 1}/{self.max_retries})...",
                        file=sys.stderr,
                        flush=True,
                    )
                self._sleep_fn(delay)
            except Exception as exc:
                if not _is_retryable_stream_error(exc) or attempt >= self.max_retries:
                    raise
                if initial and self.offset == 0 and attempt == 0:
                    delay = min(10.0, self.backoff_base_sec)
                else:
                    delay = min(30.0, self.backoff_base_sec * (2.0 ** min(attempt, 5))) + random.uniform(0.0, 0.4)
                if not _is_hf_shar_quiet():
                    print(
                        f"[HF Shar] Stream error at offset={self.offset} ({exc!r}); retrying in {delay:.1f}s "
                        f"({attempt + 1}/{self.max_retries})...",
                        file=sys.stderr,
                        flush=True,
                    )
                self._sleep_fn(delay)

    def read(self, size: int = -1) -> bytes:
        if self._eof:
            return b""
        if size == 0:
            return b""
        to_read = _HF_STREAM_CHUNK_BYTES if (size is None or size < 0) else size
        retries = 0
        while True:
            if self._eof:
                return b""
            if self._resp is None:
                self._open_from_offset(initial=False)
                if self._eof:
                    return b""
            try:
                chunk = self._resp.read(to_read)
                if chunk:
                    self.offset += len(chunk)
                    return chunk
                if self.total_size is not None and self.offset < self.total_size:
                    raise http.client.IncompleteRead(b"", self.total_size - self.offset)
                self._eof = True
                self._close_resp()
                return b""
            except Exception as exc:
                self._close_resp()
                if not _is_retryable_stream_error(exc) or retries >= self.max_retries:
                    raise
                retries += 1
                delay = min(30.0, self.backoff_base_sec * (2.0 ** min(retries - 1, 5))) + random.uniform(0.0, 0.4)
                if not _is_hf_shar_quiet():
                    print(
                        f"[HF Shar] Connection dropped at offset={self.offset}; resuming via Range in {delay:.1f}s "
                        f"({retries}/{self.max_retries})...",
                        file=sys.stderr,
                        flush=True,
                    )
                self._sleep_fn(delay)
                self._open_from_offset(initial=False)

    def readinto(self, b) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def close(self) -> None:
        self._close_resp()
        super().close()
