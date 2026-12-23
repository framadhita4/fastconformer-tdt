"""Data management: records, datasets, samplers, streaming shards, and collation."""

import importlib

from fastconformer_tdt.data.collate import collate_ctc_batch
from fastconformer_tdt.data.datasets import ManifestDataset, SyntheticSmokeDataset
from fastconformer_tdt.data.records import UtteranceRecord, encode_utterance_text
from fastconformer_tdt.data.samplers import BalancedDurationBatchSampler, BucketedDurationBatchSampler
from fastconformer_tdt.data.streaming import WebDatasetTarStreamDataset, open_tar_stream, resolve_shard_urls

# Lazy-load `lhotse` so `python -m fastconformer_tdt.data.lhotse` (used by HF Shar pipe:// streams)
# does not pre-populate `sys.modules["fastconformer_tdt.data.lhotse"]` and emit a runpy RuntimeWarning.
_LAZY_LHOTSE_ATTRS = {
    "lhotse": None,
    "LhotseCTCDataset": "LhotseCTCDataset",
    "build_lhotse_dataloader": "build_lhotse_dataloader",
    "build_lhotse_dynamic_sampler": "build_lhotse_dynamic_sampler",
    "filter_cuts_for_ctc": "filter_cuts_for_ctc",
    "has_lhotse_source": "has_lhotse_source",
    "is_lhotse_available": "is_lhotse_available",
    "load_lhotse_cuts": "load_lhotse_cuts",
}


def __getattr__(name: str):
    if name in _LAZY_LHOTSE_ATTRS:
        mod = importlib.import_module("fastconformer_tdt.data.lhotse")
        attr = _LAZY_LHOTSE_ATTRS[name]
        return mod if attr is None else getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BalancedDurationBatchSampler",
    "BucketedDurationBatchSampler",
    "LhotseCTCDataset",
    "ManifestDataset",
    "SyntheticSmokeDataset",
    "UtteranceRecord",
    "WebDatasetTarStreamDataset",
    "build_lhotse_dataloader",
    "build_lhotse_dynamic_sampler",
    "collate_ctc_batch",
    "encode_utterance_text",
    "filter_cuts_for_ctc",
    "has_lhotse_source",
    "is_lhotse_available",
    "load_lhotse_cuts",
    "open_tar_stream",
    "resolve_shard_urls",
]
