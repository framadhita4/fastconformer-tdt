"""Tests for HF Shar startup deduplication, multi-corpus prefetch scaling, and HTTP 429 Retry-After."""

import io
import sys
import types
import urllib.error
from email.message import Message
from unittest.mock import patch

from fastconformer_tdt.config import TrainConfig
from fastconformer_tdt.data.lhotse import cuts as cuts_mod
from fastconformer_tdt.data.lhotse import dataset as ds_mod
from fastconformer_tdt.data.lhotse import hf_source as hf_source_mod
from fastconformer_tdt.data.lhotse.hf_stream import _ResumableHTTPStream, _parse_retry_after_sec


def test_resolve_hf_shar_fields_memoizes_repo_calls():
    hf_source_mod.clear_hf_shar_resolve_cache()
    calls = {"dataset_info": 0, "list_repo_files": 0}

    class FakeApi:
        def dataset_info(self, repo_id, revision=None):
            calls["dataset_info"] += 1
            return types.SimpleNamespace(private=False, gated=False)

        def list_repo_files(self, repo_id, repo_type=None, revision=None):
            calls["list_repo_files"] += 1
            return [
                "sub/cuts.000000.jsonl.gz",
                "sub/recording.000000.tar",
            ]

    fake_hf = types.SimpleNamespace(
        HfApi=FakeApi,
        get_token=lambda: None,
        hf_hub_url=lambda repo_id, filename, repo_type=None, revision=None: (
            f"https://example.com/{repo_id}/{filename}"
        ),
        hf_hub_download=lambda **kwargs: (_ for _ in ()).throw(FileNotFoundError()),
        constants=types.SimpleNamespace(HF_HUB_DISABLE_PROGRESS_BARS=True),
        utils=types.SimpleNamespace(disable_progress_bars=lambda: None),
        logging=types.SimpleNamespace(set_verbosity_error=lambda: None),
    )

    with patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
        first_fields, first_meta = hf_source_mod.resolve_hf_shar_fields("hf://org/repo/sub")
        second_fields, second_meta = hf_source_mod.resolve_hf_shar_fields("hf://org/repo/sub/")

    assert calls == {"dataset_info": 1, "list_repo_files": 1}
    assert first_fields == second_fields
    assert first_meta == second_meta
    # Returned lists must be copies so callers cannot mutate cache state.
    first_fields["cuts"].append("mutated")
    assert len(second_fields["cuts"]) == 1
    hf_source_mod.clear_hf_shar_resolve_cache()


def test_inspect_shar_stats_memoizes_manifest_scans():
    cuts_mod.clear_shar_stats_cache()
    scan_calls = {"count": 0}

    fake_cut = types.SimpleNamespace(duration=2.5)

    def fake_from_jsonl_lazy(path):
        scan_calls["count"] += 1
        return [fake_cut, fake_cut]

    fake_lhotse = types.SimpleNamespace(
        CutSet=types.SimpleNamespace(from_jsonl_lazy=fake_from_jsonl_lazy),
    )

    with (
        patch.object(cuts_mod, "_require_lhotse", return_value=(fake_lhotse, None)),
        patch.object(
            cuts_mod,
            "resolve_hf_shar_fields",
            return_value=({"cuts": ["cuts.000000.jsonl.gz"], "recording": ["recording.000000.tar"]}, None),
        ),
    ):
        s1 = cuts_mod.inspect_shar_stats("hf://org/repo/no_index")
        s2 = cuts_mod.inspect_shar_stats("hf://org/repo/no_index/")

    assert s1 == (2, 5.0)
    assert s2 == (2, 5.0)
    assert scan_calls["count"] == 1
    cuts_mod.clear_shar_stats_cache()


def test_effective_hf_prefetch_ahead_scales_for_multi_corpus():
    with patch.dict("os.environ", {}, clear=True):
        assert cuts_mod._effective_hf_prefetch_ahead(1) == 2
        assert cuts_mod._effective_hf_prefetch_ahead(2) == 1
        assert cuts_mod._effective_hf_prefetch_ahead(3) == 1
        assert cuts_mod._effective_hf_prefetch_ahead(4) == 0
        assert cuts_mod._effective_hf_prefetch_ahead(12) == 0

    with patch.dict("os.environ", {"TURBOCTC_HF_SHAR_PREFETCH": "3"}, clear=True):
        assert cuts_mod._effective_hf_prefetch_ahead(12) == 3


def test_build_lhotse_dataloader_skips_bins_estimate_when_shuffle_false():
    load_calls = []

    def fake_load(**kwargs):
        load_calls.append(kwargs)
        return []

    captured_sampler = {}

    def fake_sampler(cuts, **kwargs):
        captured_sampler.update(kwargs)
        return "sampler"

    with (
        patch.object(ds_mod, "load_lhotse_cuts", side_effect=fake_load),
        patch.object(ds_mod, "filter_cuts_for_ctc", side_effect=lambda c, **kw: c),
        patch.object(ds_mod, "build_lhotse_dynamic_sampler", side_effect=fake_sampler),
        patch.object(ds_mod, "DataLoader", return_value="loader"),
    ):
        ds_mod.build_lhotse_dataloader(shar_dir="hf://org/repo/val", shuffle=False)

    assert len(load_calls) == 1
    assert captured_sampler["cuts_for_bins_estimate"] is None
    assert TrainConfig().lhotse_buffer_size == 2000


def test_resumable_http_stream_respects_retry_after_on_429():
    hdrs = Message()
    hdrs["Retry-After"] = "7"
    assert _parse_retry_after_sec(hdrs) == 7.0

    sleeps = []
    attempts = {"n": 0}

    class FakeResp:
        status = 200
        headers = {"Content-Length": "2"}

        def __init__(self):
            self._buf = io.BytesIO(b"ok")

        def read(self, n=-1):
            return self._buf.read(n)

        def close(self):
            pass

    def fake_opener(url, headers, offset, timeout):
        attempts["n"] += 1
        if attempts["n"] == 1:
            err_hdrs = Message()
            err_hdrs["Retry-After"] = "5"
            raise urllib.error.HTTPError(url, 429, "Too Many Requests", err_hdrs, None)
        return FakeResp()

    stream = _ResumableHTTPStream(
        "https://example.com/file.tar",
        opener_fn=fake_opener,
        sleep_fn=sleeps.append,
        max_retries=2,
    )
    assert stream.read(2) == b"ok"
    assert sleeps == [5.0]
