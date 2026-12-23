"""Hugging Face Hub Shar discovery, index resolution, pipe source building, and cuts download."""

import json
import os
import posixpath
import shlex
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from fastconformer_tdt.data.lhotse.common import (
    _HF_SHAR_INDEX_FILENAME,
    _extract_shar_shard_key,
    _suppress_hf_hub_output,
    parse_hf_shar_uri,
    parse_hf_shar_uri_with_slice,
)


def _pair_shar_filenames(
    cuts_files: Sequence[str],
    recording_files: Sequence[str],
) -> Tuple[List[str], List[str]]:
    """Align Lhotse Shar `cuts.*` and `recording.*` files by shard key, dropping incomplete tails."""
    cuts_by_key: Dict[str, str] = {}
    rec_by_key: Dict[str, str] = {}
    for p in sorted(cuts_files):
        key = _extract_shar_shard_key(p, "cuts")
        if key is not None:
            cuts_by_key[key] = p
    for p in sorted(recording_files):
        key = _extract_shar_shard_key(p, "recording")
        if key is not None:
            rec_by_key[key] = p

    shared_keys = sorted(set(cuts_by_key) & set(rec_by_key))
    if shared_keys:
        return [cuts_by_key[k] for k in shared_keys], [rec_by_key[k] for k in shared_keys]

    sorted_cuts = sorted(cuts_files)
    sorted_rec = sorted(recording_files)
    if sorted_cuts and len(sorted_cuts) == len(sorted_rec):
        return sorted_cuts, sorted_rec
    return [], []


def _try_read_hf_json_file(
    repo_id: str,
    rel_path: str,
    revision: str,
    hf_hub_download_fn: Callable[..., str],
) -> Optional[Dict[str, Any]]:
    try:
        local_path = hf_hub_download_fn(
            repo_id=repo_id,
            filename=rel_path,
            repo_type="dataset",
            revision=revision,
        )
    except Exception:
        return None
    try:
        with open(local_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _build_hf_file_source(
    repo_id: str,
    rel_path: str,
    revision: str,
    needs_auth: bool,
    hf_hub_url_fn: Callable[..., str],
) -> str:
    del needs_auth  # Auth & cross-host redirect safety are handled inside --stream-hf-url.
    url = hf_hub_url_fn(
        repo_id=repo_id,
        filename=rel_path,
        repo_type="dataset",
        revision=revision,
    )
    if not (isinstance(url, str) and (url.startswith("http://") or url.startswith("https://"))):
        return url
    # Keep --stream-hf-url <url> last so Lhotse's Path(source).suffixes still detects .tar / .gz.
    return (
        f"pipe:{shlex.quote(sys.executable)} -m fastconformer_tdt.data.lhotse "
        f"--hf-repo {shlex.quote(repo_id)} "
        f"--hf-file {shlex.quote(rel_path)} "
        f"--hf-revision {shlex.quote(revision or 'main')} "
        f"--stream-hf-url {shlex.quote(url)}"
    )


def _merge_hf_index_metas(
    metas: Sequence[Dict[str, Any]],
    expected_cut_basenames: Sequence[str],
) -> Optional[Dict[str, Any]]:
    """Combine one or more `shar_index*.json` payloads if they cover every paired shard."""
    if not metas:
        return None
    covered_cuts: set = set()
    total_cuts = 0
    total_sec = 0.0
    for meta in metas:
        if "kept_cuts" not in meta:
            return None
        total_cuts += int(meta["kept_cuts"])
        if "kept_sec" in meta:
            total_sec += float(meta["kept_sec"])
        elif "kept_hours" in meta:
            total_sec += float(meta["kept_hours"]) * 3600.0
        else:
            return None
        for name in meta.get("cuts") or []:
            covered_cuts.add(posixpath.basename(str(name)))
    if expected_cut_basenames and covered_cuts != set(expected_cut_basenames):
        return None
    return {
        "kept_cuts": total_cuts,
        "kept_sec": total_sec,
        "kept_hours": total_sec / 3600.0,
    }


_HF_SHAR_RESOLVE_CACHE_LOCK = threading.Lock()
_HF_SHAR_RESOLVE_CACHE: Dict[str, Tuple[Dict[str, List[str]], Optional[Dict[str, Any]]]] = {}


def clear_hf_shar_resolve_cache() -> None:
    """Clear in-process cache of resolved `hf://` Shar shard lists."""
    with _HF_SHAR_RESOLVE_CACHE_LOCK:
        _HF_SHAR_RESOLVE_CACHE.clear()


def _copy_resolved_hf_shar(
    entry: Tuple[Dict[str, List[str]], Optional[Dict[str, Any]]],
) -> Tuple[Dict[str, List[str]], Optional[Dict[str, Any]]]:
    fields, index_meta = entry
    return (
        {k: list(v) for k, v in fields.items()},
        (dict(index_meta) if index_meta is not None else None),
    )


def resolve_hf_shar_fields(uri: str) -> Tuple[Dict[str, List[str]], Optional[Dict[str, Any]]]:
    """Resolve `hf://owner/repo[/subdir]` into `CutSet.from_shar(fields=...)` sources and optional index metadata."""
    cache_key = str(uri).strip().rstrip("/")
    with _HF_SHAR_RESOLVE_CACHE_LOCK:
        cached = _HF_SHAR_RESOLVE_CACHE.get(cache_key)
    if cached is not None:
        return _copy_resolved_hf_shar(cached)

    _suppress_hf_hub_output()
    try:
        import huggingface_hub as hf_hub
    except ImportError as exc:
        raise ImportError(
            "`huggingface_hub` is required to stream Lhotse Shar shards from `hf://` URIs."
        ) from exc
    _suppress_hf_hub_output(hf_hub)

    repo_id, subdir, revision, shard_slice = parse_hf_shar_uri_with_slice(uri)
    api = hf_hub.HfApi()
    needs_auth = False
    try:
        info = api.dataset_info(repo_id=repo_id, revision=revision)
        has_token = bool(getattr(hf_hub, "get_token", lambda: None)())
        needs_auth = bool(
            (getattr(info, "private", False) or getattr(info, "gated", False)) and has_token
        )
    except Exception:
        needs_auth = False

    scoped_cuts: List[str] = []
    scoped_recs: List[str] = []
    scoped_indices: List[str] = []
    try:
        all_files = list(api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=revision))
    except Exception:
        all_files = []

    for rel in all_files:
        if posixpath.dirname(rel) != subdir:
            continue
        base = posixpath.basename(rel)
        if _extract_shar_shard_key(rel, "cuts") is not None:
            scoped_cuts.append(rel)
        elif _extract_shar_shard_key(rel, "recording") is not None:
            scoped_recs.append(rel)
        elif base == _HF_SHAR_INDEX_FILENAME or (base.startswith("shar_index.") and base.endswith(".json")):
            scoped_indices.append(rel)

    cut_rels, rec_rels = _pair_shar_filenames(scoped_cuts, scoped_recs)
    index_meta: Optional[Dict[str, Any]] = None

    if cut_rels and rec_rels:
        if scoped_indices:
            loaded_metas = [
                m
                for rel in sorted(scoped_indices)
                if (m := _try_read_hf_json_file(repo_id, rel, revision, hf_hub.hf_hub_download)) is not None
            ]
            index_meta = _merge_hf_index_metas(
                loaded_metas,
                [posixpath.basename(p) for p in cut_rels],
            )
    else:
        default_idx_rel = posixpath.join(subdir, _HF_SHAR_INDEX_FILENAME) if subdir else _HF_SHAR_INDEX_FILENAME
        fallback_meta = _try_read_hf_json_file(
            repo_id=repo_id,
            rel_path=default_idx_rel,
            revision=revision,
            hf_hub_download_fn=hf_hub.hf_hub_download,
        )
        if fallback_meta is not None:
            raw_cuts = fallback_meta.get("cuts") or []
            raw_recs = fallback_meta.get("recording") or []
            if isinstance(raw_cuts, list) and isinstance(raw_recs, list) and raw_cuts and len(raw_cuts) == len(raw_recs):
                cut_rels = [
                    posixpath.join(subdir, str(name)) if subdir and "/" not in str(name) else str(name)
                    for name in raw_cuts
                ]
                rec_rels = [
                    posixpath.join(subdir, str(name)) if subdir and "/" not in str(name) else str(name)
                    for name in raw_recs
                ]
                index_meta = fallback_meta

    if shard_slice is not None:
        cut_rels = cut_rels[shard_slice]
        rec_rels = rec_rels[shard_slice]

    if not cut_rels or not rec_rels:
        raise FileNotFoundError(
            f"No paired Lhotse Shar `cuts.*.jsonl*` and `recording.*.tar` files found at: {uri}"
        )

    scope_label = f"{repo_id}/{subdir}" if subdir else repo_id
    hours_str = ""
    if index_meta is not None:
        if "kept_hours" in index_meta:
            hours_str = f" (~{float(index_meta['kept_hours']):.2f}h)"
        elif "kept_sec" in index_meta:
            hours_str = f" (~{float(index_meta['kept_sec']) / 3600.0:.2f}h)"
    print(
        f"[HF Shar] Resolved {scope_label} -> {len(cut_rels)} paired shard(s){hours_str}",
        file=sys.stderr,
        flush=True,
    )

    cut_sources = [
        _build_hf_file_source(repo_id, rel, revision, needs_auth, hf_hub.hf_hub_url)
        for rel in cut_rels
    ]
    rec_sources = [
        _build_hf_file_source(repo_id, rel, revision, needs_auth, hf_hub.hf_hub_url)
        for rel in rec_rels
    ]
    result = ({"cuts": cut_sources, "recording": rec_sources}, index_meta)
    with _HF_SHAR_RESOLVE_CACHE_LOCK:
        _HF_SHAR_RESOLVE_CACHE[cache_key] = _copy_resolved_hf_shar(result)
    return result


def _list_hf_subdir_files(
    api: Any,
    repo_id: str,
    subdir: str,
    revision: Optional[str],
) -> List[str]:
    """List files in a single HF repo subdirectory, falling back to full repo listing."""
    if hasattr(api, "list_repo_tree"):
        try:
            items = api.list_repo_tree(
                repo_id=repo_id,
                path_in_repo=subdir or None,
                repo_type="dataset",
                revision=revision,
            )
            return [str(getattr(item, "path", item)) for item in items]
        except Exception:
            pass
    try:
        return list(api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=revision))
    except Exception:
        return []


def download_hf_shar_cuts_only(
    uri: str,
    dest_dir: str,
    max_workers: int = 8,
) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Download only `cuts.*.jsonl*` metadata from an `hf://` Shar URI without fetching audio `.tar`s."""
    try:
        import huggingface_hub as hf_hub
    except ImportError as exc:
        raise ImportError(
            "`huggingface_hub` is required to download Lhotse Shar cuts from `hf://` URIs."
        ) from exc

    repo_id, subdir, revision, shard_slice = parse_hf_shar_uri_with_slice(uri)
    api = hf_hub.HfApi()
    scope_label = f"{repo_id}/{subdir}" if subdir else repo_id
    print(f"[HF Shar] Listing files in {scope_label}...", flush=True)
    all_files = _list_hf_subdir_files(api, repo_id, subdir, revision)

    scoped_cuts = sorted(
        rel
        for rel in all_files
        if posixpath.dirname(rel) == subdir and _extract_shar_shard_key(rel, "cuts") is not None
    )
    scoped_recs = sorted(
        rel
        for rel in all_files
        if posixpath.dirname(rel) == subdir and _extract_shar_shard_key(rel, "recording") is not None
    )

    if not scoped_cuts:
        default_idx_rel = posixpath.join(subdir, _HF_SHAR_INDEX_FILENAME) if subdir else _HF_SHAR_INDEX_FILENAME
        print(f"[HF Shar] Checking fallback index {default_idx_rel}...", flush=True)
        fallback_meta = _try_read_hf_json_file(
            repo_id=repo_id,
            rel_path=default_idx_rel,
            revision=revision,
            hf_hub_download_fn=hf_hub.hf_hub_download,
        )
        if fallback_meta is not None:
            raw_cuts = fallback_meta.get("cuts") or []
            raw_recs = fallback_meta.get("recording") or []
            if isinstance(raw_cuts, list) and raw_cuts:
                scoped_cuts = [
                    posixpath.join(subdir, str(name)) if subdir and "/" not in str(name) else str(name)
                    for name in raw_cuts
                ]
            if isinstance(raw_recs, list) and raw_recs:
                scoped_recs = [
                    posixpath.join(subdir, str(name)) if subdir and "/" not in str(name) else str(name)
                    for name in raw_recs
                ]

    if shard_slice is not None:
        scoped_cuts = scoped_cuts[shard_slice]
        if scoped_recs:
            scoped_recs = scoped_recs[shard_slice]

    if not scoped_cuts:
        raise FileNotFoundError(f"No Lhotse Shar `cuts.*.jsonl*` files found at: {uri}")

    os.makedirs(dest_dir, exist_ok=True)
    total = len(scoped_cuts)
    workers = max(1, min(int(max_workers), total))
    print(
        f"[HF Shar] Found {total} cut manifest(s) in {scope_label}; "
        f"downloading with {workers} worker(s)...",
        flush=True,
    )

    def _download_one(idx_and_rel: Tuple[int, str]) -> Tuple[int, str, str]:
        idx, rel = idx_and_rel
        local_cached = hf_hub.hf_hub_download(
            repo_id=repo_id,
            filename=rel,
            repo_type="dataset",
            revision=revision,
        )
        out_path = os.path.join(dest_dir, posixpath.basename(rel))
        return idx, local_cached, out_path

    ordered_pairs: List[Optional[Tuple[str, str]]] = [None] * total
    t_dl = time.monotonic()
    last_log = t_dl
    done = 0
    total_bytes = 0
    log_step = max(1, total // 10)
    if workers == 1:
        for i, rel in enumerate(scoped_cuts):
            _, local_cached, out_path = _download_one((i, rel))
            ordered_pairs[i] = (local_cached, out_path)
            done += 1
            if os.path.exists(local_cached):
                total_bytes += os.path.getsize(local_cached)
            now = time.monotonic()
            if done == total or done % log_step == 0 or (now - last_log) >= 5.0:
                elapsed = max(1e-3, now - t_dl)
                mb = total_bytes / (1024.0 * 1024.0)
                print(
                    f"[HF Shar] Downloaded {done}/{total} cut manifest(s) "
                    f"({mb:.1f} MB in {elapsed:.1f}s, {mb / elapsed:.1f} MB/s)",
                    flush=True,
                )
                last_log = now
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_download_one, (i, rel)) for i, rel in enumerate(scoped_cuts)]
            for fut in as_completed(futures):
                idx, local_cached, out_path = fut.result()
                ordered_pairs[idx] = (local_cached, out_path)
                done += 1
                if os.path.exists(local_cached):
                    total_bytes += os.path.getsize(local_cached)
                now = time.monotonic()
                if done == total or done % log_step == 0 or (now - last_log) >= 5.0:
                    elapsed = max(1e-3, now - t_dl)
                    mb = total_bytes / (1024.0 * 1024.0)
                    print(
                        f"[HF Shar] Downloaded {done}/{total} cut manifest(s) "
                        f"({mb:.1f} MB in {elapsed:.1f}s, {mb / elapsed:.1f} MB/s)",
                        flush=True,
                    )
                    last_log = now

    manifest_pairs = [pair for pair in ordered_pairs if pair is not None]
    rec_names = [posixpath.basename(r) for r in scoped_recs]
    return manifest_pairs, rec_names
