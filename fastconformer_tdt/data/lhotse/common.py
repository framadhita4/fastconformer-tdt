"""Shared Lhotse availability, URI parsing, manifest path, and HF quiet helpers."""

import glob
import os
import posixpath
import re
from typing import Any, List, Optional, Tuple

_HF_SHAR_INDEX_FILENAME = "shar_index.json"


def is_lhotse_available() -> bool:
    """Return True if the `lhotse` package is installed and importable."""
    try:
        import lhotse  # noqa: F401

        return True
    except ImportError:
        return False


def _require_lhotse():
    try:
        import lhotse
        from lhotse.dataset import DynamicBucketingSampler

        return lhotse, DynamicBucketingSampler
    except ImportError as exc:
        raise ImportError(
            "Lhotse is required for the Lhotse data pipeline. "
            "Install it with `pip install lhotse`."
        ) from exc


def _resolve_manifest_paths(spec: str) -> List[str]:
    """Expand comma-separated paths or glob patterns to matching local manifest files."""
    paths: List[str] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        matched = sorted(glob.glob(part))
        if matched:
            paths.extend(matched)
        elif os.path.exists(part):
            paths.append(part)
    return paths


def is_hf_shar_uri(spec: Optional[str]) -> bool:
    """Return True when `spec` uses the `hf://owner/repo[/subdir]` URI scheme."""
    return bool(spec and str(spec).strip().startswith("hf://"))


_HF_SHAR_SLICE_RE = re.compile(r"\[(\d*):(\d*)\]$")


def parse_hf_shar_uri_with_slice(uri: str) -> Tuple[str, str, str, Optional[slice]]:
    """Parse `hf://owner/repo[@revision][/subdir][start:end]` into `(repo_id, subdir, revision, slice)`."""
    raw = str(uri).strip()
    shard_slice: Optional[slice] = None
    m = _HF_SHAR_SLICE_RE.search(raw)
    if m:
        start_s, end_s = m.group(1), m.group(2)
        start = int(start_s) if start_s else None
        end = int(end_s) if end_s else None
        shard_slice = slice(start, end)
        raw = raw[: m.start()].rstrip("/")
    repo_id, subdir, revision = parse_hf_shar_uri(raw)
    return repo_id, subdir, revision, shard_slice


def parse_hf_shar_uri(uri: str) -> Tuple[str, str, str]:
    """Parse `hf://owner/repo[@revision][/subdir]` into `(repo_id, subdir, revision)`."""
    raw = str(uri).strip()
    m = _HF_SHAR_SLICE_RE.search(raw)
    if m:
        raw = raw[: m.start()].rstrip("/")
    if not raw.startswith("hf://"):
        raise ValueError(f"Expected hf:// URI, got: {uri}")
    body = raw[len("hf://") :].strip("/")
    parts = [p for p in body.split("/") if p]
    if len(parts) < 2:
        raise ValueError(
            f"Invalid Hugging Face Shar URI `{uri}`; expected `hf://owner/repo[/subdir]`."
        )
    owner = parts[0]
    repo_part = parts[1]
    if "@" in repo_part:
        repo_name, revision = repo_part.split("@", 1)
    else:
        repo_name, revision = repo_part, "main"
    if not owner or not repo_name:
        raise ValueError(f"Invalid Hugging Face repository in URI: {uri}")
    subdir = "/".join(parts[2:])
    return f"{owner}/{repo_name}", subdir, (revision or "main")


def _extract_shar_shard_key(filename: str, kind: str) -> Optional[str]:
    base = posixpath.basename(filename)
    if kind == "cuts":
        if base.startswith("cuts.") and ".jsonl" in base:
            return base[len("cuts.") :].split(".jsonl", 1)[0]
        return None
    if kind == "recording":
        if base.startswith("recording.") and base.endswith(".tar"):
            return base[len("recording.") : -len(".tar")]
        return None
    raise ValueError(f"Unknown Shar field kind: {kind}")


def _resolve_shar_dirs(spec: str) -> List[str]:
    """Expand comma-separated local paths/globs or `hf://` URIs to Lhotse Shar locations."""
    dirs: List[str] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if is_hf_shar_uri(part):
            dirs.append(part.rstrip("/"))
            continue
        matched = sorted(p for p in glob.glob(part) if os.path.isdir(p))
        if matched:
            dirs.extend(matched)
        elif os.path.isdir(part):
            dirs.append(part)
    return dirs


def _extract_cut_text(cut: Any) -> str:
    """Extract concatenated supervision text from a Lhotse Cut."""
    sups = getattr(cut, "supervisions", None) or []
    parts = [str(s.text).strip() for s in sups if getattr(s, "text", None)]
    return " ".join(p for p in parts if p)


def _extract_cut_utt_id(cut: Any) -> str:
    """Resolve utterance ID from cut.id or its first supervision ID."""
    cid = str(getattr(cut, "id", "") or "")
    if cid:
        return cid
    sups = getattr(cut, "supervisions", None) or []
    if sups and getattr(sups[0], "id", None):
        return str(sups[0].id)
    return ""


def _is_hf_shar_quiet() -> bool:
    return os.environ.get("TURBOCTC_HF_SHAR_QUIET", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _suppress_hf_hub_output(hf_hub: Any = None) -> None:
    """Suppress noisy `huggingface_hub` / `hf_xet` progress bars and info logs during shard streaming."""
    if not _is_hf_shar_quiet():
        return
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    if hf_hub is None:
        return
    constants = getattr(hf_hub, "constants", None)
    if getattr(constants, "HF_HUB_DISABLE_PROGRESS_BARS", None) is not False:
        utils = getattr(hf_hub, "utils", None)
        disable_fn = getattr(utils, "disable_progress_bars", None)
        if callable(disable_fn):
            try:
                disable_fn()
            except Exception:
                pass
    hf_logging = getattr(hf_hub, "logging", None)
    set_err = getattr(hf_logging, "set_verbosity_error", None)
    if callable(set_err):
        try:
            set_err()
        except Exception:
            pass
