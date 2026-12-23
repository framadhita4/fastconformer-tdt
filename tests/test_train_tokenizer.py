"""Tests for `train_tokenizer.py` and HF Shar cuts-only slicing."""

import gzip
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

from fastconformer_tdt.config import FastConformerTDTConfig, TrainConfig
from fastconformer_tdt.data.lhotse.hf_cache import _download_or_open_cached_hf_url
from fastconformer_tdt.data.lhotse.hf_source import download_hf_shar_cuts_only
import train_tokenizer


def _write_jsonl(path: Path, rows, gz: bool = False) -> Path:
    opener = gzip.open if gz else open
    with opener(path, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def test_parse_args_uses_project_config_defaults():
    model_cfg = FastConformerTDTConfig()
    train_cfg = TrainConfig()
    args = train_tokenizer.parse_args(["--shar_dir", "hf://org/repo/train"])
    assert args.vocab_size == model_cfg.vocab_size == 1280
    assert args.blank_id == model_cfg.blank_id == 0
    assert args.text_mode == train_cfg.text_mode == "pnc"
    assert args.numbers_to_words is train_cfg.numbers_to_words is False
    assert args.byte_fallback is True
    assert args.input_sentence_size == 2_000_000
    assert args.model_prefix == "tokenizer/spm_id_bpe1280"


def test_multiple_local_shar_dirs_and_hf_repos_ignore_audio(tmp_path: Path):
    # Local Shar dir 1 (includes a dummy recording.000000.tar that must never be read)
    shar1 = tmp_path / "shar1"
    shar1.mkdir()
    _write_jsonl(
        shar1 / "cuts.000000.jsonl.gz",
        [
            {"id": "a1", "supervisions": [{"text": "Halo Rp50.000, literally vibe banget!"}]},
            {"id": "a2", "supervisions": [{"text": "  "}]},
        ],
        gz=True,
    )
    (shar1 / "recording.000000.tar").write_bytes(b"NOT_VALID_TAR_MUST_NOT_BE_READ")

    # Local Shar dir 2
    shar2 = tmp_path / "shar2"
    shar2.mkdir()
    _write_jsonl(
        shar2 / "cuts.000000.jsonl",
        [{"id": "b1", "supervisions": [{"text": "Tahun 2026 kita uji model TDT."}]}],
        gz=False,
    )

    # Fake HF downloaded cut manifests for 2 different repos
    hf_cut_a = _write_jsonl(
        tmp_path / "hf_a_cuts.jsonl.gz",
        [{"id": "h1", "supervisions": [{"text": "Selamat pagi, ini repo HF pertama!"}]}],
        gz=True,
    )
    hf_cut_b = _write_jsonl(
        tmp_path / "hf_b_cuts.jsonl",
        [{"id": "h2", "supervisions": [{"text": "Ini repo HF kedua, oke gas."}]}],
        gz=False,
    )

    # Plain manifest and plain text
    manifest = _write_jsonl(
        tmp_path / "manifest.jsonl",
        [{"text": "Baris dari manifest JSONL 123."}],
    )
    txt = tmp_path / "extra.txt"
    txt.write_text("Baris dari file teks biasa.\n\n", encoding="utf-8")

    called_uris = []

    def fake_download_cuts(uri: str, dest_dir: str, max_workers: int = 8):
        called_uris.append(uri)
        if "repo-a" in uri:
            return [(str(hf_cut_a), str(Path(dest_dir) / "cuts.000000.jsonl.gz"))], ["recording.000000.tar"]
        return [(str(hf_cut_b), str(Path(dest_dir) / "cuts.000000.jsonl"))], ["recording.000000.tar"]

    sources = train_tokenizer._resolve_source_files(
        shar_specs=[str(shar1), str(shar2), "hf://org/repo-a/train", "hf://org/repo-b/train[0:5]"],
        cuts_specs=[],
        manifest_specs=[str(manifest)],
        text_specs=[str(txt)],
        hf_cache_dir=str(tmp_path / "hf_cache"),
        hf_max_workers=4,
        download_cuts_fn=fake_download_cuts,
    )

    assert called_uris == ["hf://org/repo-a/train", "hf://org/repo-b/train[0:5]"]
    out_corpus = tmp_path / "corpus.txt"
    total = train_tokenizer.build_tokenizer_corpus(
        sources,
        str(out_corpus),
        text_mode="pnc",
        numbers_to_words=False,
    )
    lines = out_corpus.read_text(encoding="utf-8").splitlines()
    assert total == len(lines) == 6
    assert "Halo Rp50.000, literally vibe banget!" in lines
    assert "Tahun 2026 kita uji model TDT." in lines
    assert "Selamat pagi, ini repo HF pertama!" in lines
    assert "Ini repo HF kedua, oke gas." in lines
    assert "Baris dari manifest JSONL 123." in lines
    assert "Baris dari file teks biasa." in lines


def test_max_lines_per_source_caps_each_source(tmp_path: Path):
    src_a = tmp_path / "a.txt"
    src_b = tmp_path / "b.txt"
    src_a.write_text("\n".join(f"Kalimat A nomor {i}." for i in range(50)), encoding="utf-8")
    src_b.write_text("\n".join(f"Kalimat B nomor {i}." for i in range(10)), encoding="utf-8")

    out_corpus = tmp_path / "corpus.txt"
    total = train_tokenizer.build_tokenizer_corpus(
        [("a", "text", [str(src_a)]), ("b", "text", [str(src_b)])],
        str(out_corpus),
        text_mode="pnc",
        numbers_to_words=False,
        max_lines_per_source=12,
        seed=7,
    )
    assert total == 22  # 12 sampled from A + all 10 from B


def test_main_prepare_only_with_mixed_cli_specs(tmp_path: Path):
    t1 = tmp_path / "t1.txt"
    t2 = tmp_path / "t2.txt"
    t1.write_text("Satu dua, 2026!\n", encoding="utf-8")
    t2.write_text("Tiga empat?\n", encoding="utf-8")
    out_corpus = tmp_path / "out.txt"

    result = train_tokenizer.main(
        [
            "--text_path",
            f"{t1},{t2}",
            "--corpus_path",
            str(out_corpus),
            "--prepare_only",
        ]
    )
    assert result == str(out_corpus)
    assert out_corpus.read_text(encoding="utf-8").splitlines() == [
        "Satu dua, 2026!",
        "Tiga empat?",
    ]


def test_download_hf_shar_cuts_only_applies_slice_once(tmp_path: Path):
    fake_files = [
        f"train/cuts.{i:06d}.jsonl.gz" for i in range(6)
    ] + [
        f"train/recording.{i:06d}.tar" for i in range(6)
    ]
    downloaded = []

    class FakeApi:
        def list_repo_tree(self, repo_id, path_in_repo, repo_type, revision):
            return [types.SimpleNamespace(path=p) for p in fake_files]

    def fake_download(repo_id, filename, repo_type, revision):
        downloaded.append(filename)
        p = tmp_path / Path(filename).name
        p.write_bytes(b"ok")
        return str(p)

    fake_hf_hub = types.SimpleNamespace(HfApi=FakeApi, hf_hub_download=fake_download)
    with patch.dict(sys.modules, {"huggingface_hub": fake_hf_hub}):
        pairs, rec_names = download_hf_shar_cuts_only(
            "hf://org/demo/train[2:5]",
            dest_dir=str(tmp_path / "dest"),
            max_workers=1,
        )

    assert downloaded == [
        "train/cuts.000002.jsonl.gz",
        "train/cuts.000003.jsonl.gz",
        "train/cuts.000004.jsonl.gz",
    ]
    assert len(pairs) == 3
    assert rec_names == [
        "recording.000002.tar",
        "recording.000003.tar",
        "recording.000004.tar",
    ]


def test_end_to_end_sentencepiece_training(tmp_path: Path):
    pytest.importorskip("sentencepiece")
    txt = tmp_path / "corpus.txt"
    txt.write_text(
        "\n".join(
            [
                "Halo Rp50.000, literally vibe banget! 2026?",
                "Selamat datang di uji coba tokenizer FastConformer TDT.",
                "Bahasa Indonesia campur English code-switching dan tanda baca: titik, koma, tanda tanya?",
            ]
            * 40
        ),
        encoding="utf-8",
    )
    prefix = str(tmp_path / "tok" / "spm_test")
    model_path = train_tokenizer.main(
        [
            "--text_path",
            str(txt),
            "--model_prefix",
            prefix,
            "--vocab_size",
            "320",
        ]
    )
    assert Path(model_path).exists()


def test_hf_shar_download_logs_to_stderr_only(tmp_path: Path, capsys):
    import io

    payload = b"hello-shar-bytes"

    class FakeResp(io.BytesIO):
        def __init__(self, data: bytes):
            super().__init__(data)
            self.status = 200
            self.headers = {"Content-Length": str(len(data))}

        def close(self):
            super().close()

    def fake_opener(url, headers, offset, timeout):
        return FakeResp(payload[offset:])

    cache_dir = str(tmp_path / "cache")
    fh = _download_or_open_cached_hf_url(
        "https://huggingface.co/datasets/org/demo/resolve/main/recording.000000.tar",
        headers={},
        cache_dir=cache_dir,
        max_cache_bytes=1024 * 1024,
        min_free_bytes=0,
        timeout=5.0,
        max_retries=1,
        opener_fn=fake_opener,
        hf_repo="org/demo",
        hf_file="recording.000000.tar",
    )
    assert fh is not None and fh.read() == payload
    fh.close()

    # Second open should log a cache hit
    fh2 = _download_or_open_cached_hf_url(
        "https://huggingface.co/datasets/org/demo/resolve/main/recording.000000.tar",
        headers={},
        cache_dir=cache_dir,
        max_cache_bytes=1024 * 1024,
        min_free_bytes=0,
        timeout=5.0,
        max_retries=1,
        opener_fn=fake_opener,
        hf_repo="org/demo",
        hf_file="recording.000000.tar",
    )
    assert fh2 is not None
    fh2.close()

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Downloading org/demo/recording.000000.tar" in captured.err
    assert "Downloaded org/demo/recording.000000.tar" in captured.err
    assert "Cache hit: org/demo/recording.000000.tar" in captured.err

    # Env opt-out silences download logs
    with patch.dict("os.environ", {"TURBOCTC_HF_SHAR_DL_LOG": "0"}):
        fh3 = _download_or_open_cached_hf_url(
            "https://huggingface.co/datasets/org/demo/resolve/main/recording.000000.tar",
            headers={},
            cache_dir=cache_dir,
            max_cache_bytes=1024 * 1024,
            min_free_bytes=0,
            timeout=5.0,
            max_retries=1,
            opener_fn=fake_opener,
            hf_repo="org/demo",
            hf_file="recording.000000.tar",
        )
        assert fh3 is not None
        fh3.close()
    assert capsys.readouterr().err == ""

