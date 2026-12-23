"""Lhotse lazy CutSet/Shar loading, DynamicBucketingSampler, HF Shar streaming, and PyTorch Dataset."""

from fastconformer_tdt.data.lhotse.common import (
    _HF_SHAR_INDEX_FILENAME,
    _extract_cut_text,
    _extract_cut_utt_id,
    _extract_shar_shard_key,
    _is_hf_shar_quiet,
    _require_lhotse,
    _resolve_manifest_paths,
    _resolve_shar_dirs,
    _suppress_hf_hub_output,
    is_hf_shar_uri,
    is_lhotse_available,
    parse_hf_shar_uri,
)
from fastconformer_tdt.data.lhotse.cuts import (
    filter_cuts_for_ctc,
    inspect_cutset_stats,
    inspect_shar_stats,
    load_lhotse_cuts,
)
from fastconformer_tdt.data.lhotse.dataset import (
    LhotseCTCDataset,
    build_lhotse_dataloader,
    build_lhotse_dynamic_sampler,
    has_lhotse_source,
)
from fastconformer_tdt.data.lhotse.hf_cache import (
    _download_or_open_cached_hf_url,
    _get_hf_shar_cache_settings,
    _sanitize_cache_basename,
    _should_use_hf_hub_fast_download,
    _try_hf_hub_download_to_cache,
)
from fastconformer_tdt.data.lhotse.hf_prefetch import _PrefetchingHFSharCutSet
from fastconformer_tdt.data.lhotse.hf_source import (
    _build_hf_file_source,
    download_hf_shar_cuts_only,
    resolve_hf_shar_fields,
)
from fastconformer_tdt.data.lhotse.hf_stream import (
    _CrossHostSafeRedirectHandler,
    _ResumableHTTPStream,
)

__all__ = [
    "LhotseCTCDataset",
    "build_lhotse_dataloader",
    "build_lhotse_dynamic_sampler",
    "download_hf_shar_cuts_only",
    "filter_cuts_for_ctc",
    "has_lhotse_source",
    "inspect_cutset_stats",
    "inspect_shar_stats",
    "is_hf_shar_uri",
    "is_lhotse_available",
    "load_lhotse_cuts",
    "parse_hf_shar_uri",
    "resolve_hf_shar_fields",
]
