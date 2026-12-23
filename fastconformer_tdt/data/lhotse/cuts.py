"""Lazy Lhotse CutSet loading, Shar/CutSet stats inspection, corpus balancing, and CTC filtering."""

import glob
import inspect
import os
import sys
import threading
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from fastconformer_tdt.data.lhotse.common import (
    _extract_cut_text,
    _extract_cut_utt_id,
    _require_lhotse,
    _resolve_manifest_paths,
    _resolve_shar_dirs,
    is_hf_shar_uri,
)
from fastconformer_tdt.data.lhotse.hf_prefetch import (
    _PrefetchingHFSharCutSet,
    _get_hf_shar_prefetch_ahead,
)
from fastconformer_tdt.data.lhotse.hf_source import resolve_hf_shar_fields
from fastconformer_tdt.preprocessing.text import is_ctc_length_valid, normalize_text_for_mode


def _parse_corpus_weights(
    weights_spec: Optional[Union[str, Sequence[float]]],
    num_corpora: int,
) -> Optional[List[float]]:
    if weights_spec is None:
        return None
    if isinstance(weights_spec, str):
        parts = [float(p.strip()) for p in weights_spec.split(",") if p.strip()]
    else:
        parts = [float(p) for p in weights_spec]
    if not parts:
        return None
    if len(parts) != num_corpora:
        raise ValueError(
            f"Expected {num_corpora} corpus weights, got {len(parts)}: {parts}"
        )
    if any(w <= 0.0 for w in parts):
        raise ValueError(f"All corpus weights must be > 0, got {parts}")
    return parts


_SHAR_STATS_CACHE_LOCK = threading.Lock()
_SHAR_STATS_CACHE: Dict[str, Tuple[int, float]] = {}


def clear_shar_stats_cache() -> None:
    """Clear in-process cache of `inspect_shar_stats()` results."""
    with _SHAR_STATS_CACHE_LOCK:
        _SHAR_STATS_CACHE.clear()


def inspect_shar_stats(shar_dir: str) -> Tuple[int, float]:
    """Count cuts and total audio seconds in a local or `hf://` Lhotse Shar location without reading `.tar` audio."""
    cache_key = str(shar_dir).strip().rstrip("/")
    with _SHAR_STATS_CACHE_LOCK:
        cached = _SHAR_STATS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    lhotse, _ = _require_lhotse()
    if is_hf_shar_uri(shar_dir):
        fields, index_meta = resolve_hf_shar_fields(shar_dir)
        if index_meta is not None and "kept_cuts" in index_meta:
            kept_cuts = int(index_meta["kept_cuts"])
            if "kept_sec" in index_meta:
                res = (kept_cuts, float(index_meta["kept_sec"]))
                with _SHAR_STATS_CACHE_LOCK:
                    _SHAR_STATS_CACHE[cache_key] = res
                return res
            if "kept_hours" in index_meta:
                res = (kept_cuts, float(index_meta["kept_hours"]) * 3600.0)
                with _SHAR_STATS_CACHE_LOCK:
                    _SHAR_STATS_CACHE[cache_key] = res
                return res
        shar_cuts = fields["cuts"]
    else:
        shar_cuts = sorted(glob.glob(os.path.join(shar_dir, "cuts*.jsonl*")))
        if not shar_cuts:
            raise FileNotFoundError(f"No Lhotse Shar cut manifests found in: {shar_dir}")
    count = 0
    total_sec = 0.0
    if len(shar_cuts) > 1:
        print(
            f"[Lhotse] Inspecting {len(shar_cuts)} cut manifest(s) in {shar_dir}...",
            file=sys.stderr,
            flush=True,
        )
    for manifest_file in shar_cuts:
        for cut in lhotse.CutSet.from_jsonl_lazy(manifest_file):
            count += 1
            total_sec += float(getattr(cut, "duration", 0.0) or 0.0)
    res = (count, total_sec)
    with _SHAR_STATS_CACHE_LOCK:
        _SHAR_STATS_CACHE[cache_key] = res
    return res


def inspect_cutset_stats(cuts_path: str) -> Tuple[int, float]:
    """Count cuts and total audio seconds in a Lhotse CutSet manifest."""
    lhotse, _ = _require_lhotse()
    count = 0
    total_sec = 0.0
    for cut in lhotse.CutSet.from_jsonl_lazy(cuts_path):
        count += 1
        total_sec += float(getattr(cut, "duration", 0.0) or 0.0)
    return count, total_sec


def _build_balanced_muxed_cuts(
    cut_sets: Sequence[Any],
    counts: Sequence[int],
    durations_sec: Sequence[float],
    balance_alpha: Optional[float] = 0.8,
    corpus_weights: Optional[Union[str, Sequence[float]]] = None,
    seed: Union[int, str] = 42,
):
    """Temperature-balance multiple lazy CutSets via proportional repeat + `CutSet.mux`."""
    lhotse, _ = _require_lhotse()
    n_corpora = len(cut_sets)
    explicit_w = _parse_corpus_weights(corpus_weights, n_corpora)
    if explicit_w is not None:
        raw_w = explicit_w
    elif balance_alpha is not None:
        raw_w = [max(d, 1e-6) ** float(balance_alpha) for d in durations_sec]
    else:
        raw_w = [1.0 for _ in range(n_corpora)]

    total_w = sum(raw_w)
    probs = [w / total_w for w in raw_w]
    rates = [probs[i] / max(1, counts[i]) for i in range(n_corpora)]
    min_rate = min(rates)

    prepared = []
    for cs, cnt, rate in zip(cut_sets, counts, rates):
        rep = max(1, int(round(rate / max(min_rate, 1e-12)))) if cnt > 0 else 1
        prepared.append(cs.repeat(times=rep, preserve_id=True) if rep > 1 else cs)

    return lhotse.CutSet.mux(*prepared, weights=probs, stop_early=False, seed=seed)


def _supports_indexed_kwarg(fn: Callable[..., Any]) -> bool:
    try:
        return "indexed" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _has_local_cutset_index(path: str) -> bool:
    return any(os.path.exists(f"{path}{suffix}") for suffix in (".idx", ".gzidx"))


def _has_local_shar_index(shar_dir: str) -> bool:
    return bool(
        glob.glob(os.path.join(shar_dir, "*.idx"))
        or glob.glob(os.path.join(shar_dir, "*.gzidx"))
        or glob.glob(os.path.join(shar_dir, "*.idxpack"))
    )


def _load_cutset_lazy_single(path: str):
    lhotse, _ = _require_lhotse()
    if _supports_indexed_kwarg(lhotse.CutSet.from_file) and _has_local_cutset_index(path):
        try:
            return lhotse.CutSet.from_file(path, indexed=True)
        except Exception:
            pass
    return lhotse.CutSet.from_jsonl_lazy(path)


def _effective_hf_prefetch_ahead(num_corpora: int) -> int:
    """Scale default HF Shar prefetch-ahead down for multi-corpus muxing to avoid 429s and cache thrashing."""
    if "TURBOCTC_HF_SHAR_PREFETCH" in os.environ:
        return _get_hf_shar_prefetch_ahead()
    if num_corpora >= 4:
        return 0
    if num_corpora >= 2:
        return 1
    return _get_hf_shar_prefetch_ahead()


def _open_single_hf_shar_source(
    location: str,
    *,
    split_for_dataloading: bool,
    shuffle_shards: bool,
    stateful_shuffle: bool,
    seed: Union[int, str],
    slice_length: Optional[int],
    cuts_only: bool,
    prefetch_ahead: Optional[int] = None,
):
    """Open an `hf://` Lhotse Shar location with background next-shard prefetching when enabled."""
    lhotse, _ = _require_lhotse()
    CutSet = lhotse.CutSet
    resolved_fields, _ = resolve_hf_shar_fields(location)
    if cuts_only:
        return CutSet.from_shar(
            fields={"cuts": resolved_fields["cuts"]},
            split_for_dataloading=split_for_dataloading,
            shuffle_shards=shuffle_shards,
            stateful_shuffle=stateful_shuffle,
            seed=seed,
            slice_length=slice_length,
        )
    eff_ahead = _get_hf_shar_prefetch_ahead() if prefetch_ahead is None else max(0, int(prefetch_ahead))
    if (
        not split_for_dataloading
        and slice_length is None
        and len(resolved_fields["cuts"]) > 1
        and eff_ahead > 0
    ):
        return CutSet(
            _PrefetchingHFSharCutSet(
                cut_sources=resolved_fields["cuts"],
                rec_sources=resolved_fields["recording"],
                shuffle_shards=shuffle_shards,
                stateful_shuffle=stateful_shuffle,
                seed=seed,
                slice_length=slice_length,
                prefetch_ahead=eff_ahead,
            )
        )
    return CutSet.from_shar(
        fields=resolved_fields,
        split_for_dataloading=split_for_dataloading,
        shuffle_shards=shuffle_shards,
        stateful_shuffle=stateful_shuffle,
        seed=seed,
        slice_length=slice_length,
    )


class _ChainedLazyCutSets:
    """Re-iterable lazy chain over multiple CutSets without materializing in RAM."""

    def __init__(self, cut_sets: Sequence[Any]) -> None:
        self.cut_sets = list(cut_sets)

    def __iter__(self):
        for cs in self.cut_sets:
            yield from cs


def _chain_cutsets_lazy(cut_sets: Sequence[Any]):
    """Combine multiple lazy CutSets sequentially without materializing them in RAM."""
    lhotse, _ = _require_lhotse()
    return lhotse.CutSet(_ChainedLazyCutSets(cut_sets))


def load_lhotse_cuts(
    cuts_path: Optional[str] = None,
    recordings_path: Optional[str] = None,
    supervisions_path: Optional[str] = None,
    shar_dir: Optional[str] = None,
    shar_fields: Optional[Dict[str, Sequence[str]]] = None,
    split_for_dataloading: bool = False,
    shuffle_shards: bool = False,
    stateful_shuffle: bool = True,
    seed: Union[int, str] = 42,
    slice_length: Optional[int] = None,
    trim_to_supervisions: bool = False,
    balance_alpha: Optional[float] = None,
    corpus_weights: Optional[Union[str, Sequence[float]]] = None,
    balance_corpora: bool = True,
    cuts_only: bool = False,
):
    """Load a Lhotse `CutSet` lazily from Shar shards (single or comma-separated), CutSet JSONL(.gz), or Recording+Supervision manifests."""
    lhotse, _ = _require_lhotse()
    CutSet = lhotse.CutSet

    if shar_dir is not None or shar_fields is not None:
        if shar_fields is not None:
            effective_fields = (
                {"cuts": shar_fields["cuts"]}
                if cuts_only and "cuts" in shar_fields
                else shar_fields
            )
            cuts = CutSet.from_shar(
                fields=effective_fields,
                in_dir=shar_dir,
                split_for_dataloading=split_for_dataloading,
                shuffle_shards=shuffle_shards,
                stateful_shuffle=stateful_shuffle,
                seed=seed,
                slice_length=slice_length,
            )
        else:
            assert shar_dir is not None
            shar_dirs = _resolve_shar_dirs(shar_dir)
            if not shar_dirs:
                raise FileNotFoundError(f"Lhotse Shar directory not found: {shar_dir}")

            eff_prefetch = _effective_hf_prefetch_ahead(len(shar_dirs))

            def _open_single_shar(location: str):
                if is_hf_shar_uri(location):
                    return _open_single_hf_shar_source(
                        location,
                        split_for_dataloading=split_for_dataloading,
                        shuffle_shards=shuffle_shards,
                        stateful_shuffle=stateful_shuffle,
                        seed=seed,
                        slice_length=slice_length,
                        cuts_only=cuts_only,
                        prefetch_ahead=eff_prefetch,
                    )
                if cuts_only:
                    local_cuts = sorted(glob.glob(os.path.join(location, "cuts*.jsonl*")))
                    if local_cuts:
                        return CutSet.from_shar(
                            fields={"cuts": local_cuts},
                            split_for_dataloading=split_for_dataloading,
                            shuffle_shards=shuffle_shards,
                            stateful_shuffle=stateful_shuffle,
                            seed=seed,
                            slice_length=slice_length,
                        )
                shar_kwargs: Dict[str, Any] = {
                    "in_dir": location,
                    "split_for_dataloading": split_for_dataloading,
                    "shuffle_shards": shuffle_shards,
                    "stateful_shuffle": stateful_shuffle,
                    "seed": seed,
                    "slice_length": slice_length,
                }
                if _supports_indexed_kwarg(CutSet.from_shar) and _has_local_shar_index(location):
                    try:
                        return CutSet.from_shar(indexed=True, **shar_kwargs)
                    except Exception:
                        pass
                return CutSet.from_shar(**shar_kwargs)

            if len(shar_dirs) == 1:
                cuts = _open_single_shar(shar_dirs[0])
            else:
                print(
                    f"[Lhotse] Opening {len(shar_dirs)} Shar corpora (balance_corpora={balance_corpora})...",
                    file=sys.stderr,
                    flush=True,
                )
                cut_sets = [_open_single_shar(d) for d in shar_dirs]
                if balance_corpora:
                    stats = []
                    for idx, d in enumerate(shar_dirs, start=1):
                        print(
                            f"[Lhotse] Inspecting corpus [{idx}/{len(shar_dirs)}]: {d}",
                            file=sys.stderr,
                            flush=True,
                        )
                        c_count, c_sec = inspect_shar_stats(d)
                        print(
                            f"[Lhotse] Corpus [{idx}/{len(shar_dirs)}] -> cuts={c_count}, hours={c_sec / 3600.0:.2f}h",
                            file=sys.stderr,
                            flush=True,
                        )
                        stats.append((c_count, c_sec))
                    counts = [s[0] for s in stats]
                    durations = [s[1] for s in stats]
                    cuts = _build_balanced_muxed_cuts(
                        cut_sets=cut_sets,
                        counts=counts,
                        durations_sec=durations,
                        balance_alpha=(0.8 if (balance_alpha is None and corpus_weights is None) else balance_alpha),
                        corpus_weights=corpus_weights,
                        seed=seed,
                    )
                else:
                    cuts = _chain_cutsets_lazy(cut_sets)
    elif cuts_path is not None:
        resolved = _resolve_manifest_paths(cuts_path)
        if not resolved:
            raise FileNotFoundError(f"No Lhotse CutSet manifest matched: {cuts_path}")
        if len(resolved) == 1:
            cuts = _load_cutset_lazy_single(resolved[0])
        else:
            cut_sets = [_load_cutset_lazy_single(p) for p in resolved]
            if balance_corpora and (balance_alpha is not None or corpus_weights is not None):
                stats = [inspect_cutset_stats(p) for p in resolved]
                counts = [s[0] for s in stats]
                durations = [s[1] for s in stats]
                cuts = _build_balanced_muxed_cuts(
                    cut_sets=cut_sets,
                    counts=counts,
                    durations_sec=durations,
                    balance_alpha=balance_alpha,
                    corpus_weights=corpus_weights,
                    seed=seed,
                )
            else:
                cuts = CutSet.mux(*cut_sets) if shuffle_shards else _chain_cutsets_lazy(cut_sets)
    elif recordings_path is not None:
        if not os.path.exists(recordings_path):
            raise FileNotFoundError(f"Lhotse RecordingSet manifest not found: {recordings_path}")
        recs = lhotse.RecordingSet.from_jsonl(recordings_path)
        sups = None
        if supervisions_path is not None:
            if not os.path.exists(supervisions_path):
                raise FileNotFoundError(f"Lhotse SupervisionSet manifest not found: {supervisions_path}")
            sups = lhotse.SupervisionSet.from_jsonl(supervisions_path)
        cuts = CutSet.from_manifests(recordings=recs, supervisions=sups, lazy=False)
    else:
        raise ValueError(
            "Provide one of `shar_dir`, `shar_fields`, `cuts_path`, or `recordings_path`."
        )

    if trim_to_supervisions:
        cuts = cuts.trim_to_supervisions(keep_overlapping=False)
    return cuts


def filter_cuts_for_ctc(
    cuts: Any,
    min_duration_sec: float = 0.5,
    max_duration_sec: float = 25.0,
    tokenizer: Optional[Any] = None,
    filter_ctc_invalid: bool = False,
    frame_rate_hz: float = 12.5,
    max_ctc_length_ratio: float = 0.75,
    allowed_ids: Optional[set] = None,
    normalize_text: bool = True,
    text_mode: str = "lowercase",
    numbers_to_words: Optional[bool] = None,
):
    """Apply lazy Lhotse filter predicate for duration, transcript validity, CTC length, and teacher IDs."""

    def _predicate(cut: Any) -> bool:
        dur = float(getattr(cut, "duration", 0.0) or 0.0)
        if dur < min_duration_sec or dur > max_duration_sec:
            return False

        if allowed_ids is not None:
            utt_id = _extract_cut_utt_id(cut)
            if utt_id not in allowed_ids:
                return False

        raw_text = _extract_cut_text(cut)
        custom = getattr(cut, "custom", None) or {}
        custom_toks = custom.get("token_ids") if isinstance(custom, dict) else None

        if tokenizer is not None:
            text = (
                normalize_text_for_mode(raw_text, text_mode=text_mode, numbers_to_words=numbers_to_words)
                if normalize_text
                else raw_text.strip()
            )
            if not text:
                return False
            token_ids = tokenizer.encode(text)
        elif custom_toks is not None:
            token_ids = [int(t) for t in custom_toks]
        else:
            text = (
                normalize_text_for_mode(raw_text, text_mode=text_mode, numbers_to_words=numbers_to_words)
                if normalize_text
                else raw_text.strip()
            )
            if not text:
                return False
            token_ids = None

        if filter_ctc_invalid and token_ids is not None:
            if not is_ctc_length_valid(
                dur,
                token_ids,
                frame_rate_hz=frame_rate_hz,
                max_length_ratio=max_ctc_length_ratio,
            ):
                return False
        return True

    return cuts.filter(_predicate)
