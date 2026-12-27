"""Unit tests for Lhotse-native augmentation pipeline (PerturbSpeed, RIR, CutMix, Lowpass)."""

import os
import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf
import torch

lhotse = pytest.importorskip("lhotse")

from fastconformer_tdt.augmentation import (
    StreamingCutMix,
    StreamingReverbWithRIR,
    build_lhotse_cut_transforms,
    export_cutset_to_shar,
    load_lhotse_noise_cuts,
    load_lhotse_rir_recordings,
)
from fastconformer_tdt.config import TrainConfig
from fastconformer_tdt.data.lhotse.dataset import LhotseCTCDataset, build_lhotse_dataloader
from fastconformer_tdt.training.train_tdt import _apply_cli_overrides, _parse_args


def _write_wav(path: str, samples: np.ndarray, sr: int = 16000) -> str:
    sf.write(path, samples.astype(np.float32), sr)
    return path


def _make_synthetic_manifests(tmp_path):
    sr = 16000
    rng = np.random.default_rng(123)

    # Two speech utterances (2.0s and 2.5s)
    speech_cuts = []
    for i, dur in enumerate((2.0, 2.5)):
        wav_path = _write_wav(str(tmp_path / f"speech_{i}.wav"), rng.normal(0, 0.1, int(sr * dur)), sr)
        rec = lhotse.Recording.from_file(wav_path, recording_id=f"sp_{i}")
        sup = lhotse.SupervisionSegment(
            id=f"sup_{i}",
            recording_id=f"sp_{i}",
            start=0.0,
            duration=dur,
            text=f"Halo dunia ke {i + 1}.",
            language="id",
        )
        cut = rec.to_cut().with_id(f"cut_{i}")
        cut.supervisions = [sup]
        cut.custom = {"token_ids": [2, 3, 4, 5 + i]}
        speech_cuts.append(cut)
    speech_cs = lhotse.CutSet.from_cuts(speech_cuts)
    speech_path = str(tmp_path / "speech_cuts.jsonl.gz")
    speech_cs.to_file(speech_path)

    # Noise clip shorter than speech (1.0s) to verify pad_to_longest=False and offset mixing
    noise_path = _write_wav(str(tmp_path / "noise_0.wav"), rng.normal(0, 0.05, sr), sr)
    noise_rec = lhotse.Recording.from_file(noise_path, recording_id="noise_0")
    noise_cs = lhotse.CutSet.from_manifests(
        recordings=lhotse.RecordingSet.from_recordings([noise_rec])
    )
    noise_manifest = str(tmp_path / "musan_cuts.jsonl.gz")
    noise_cs.to_file(noise_manifest)

    # Synthetic impulse response (0.25s exponential decay)
    rir = np.zeros(int(sr * 0.25), dtype=np.float32)
    rir[0] = 1.0
    rir[600] = 0.35
    rir[1500] = 0.15
    rir_wav = _write_wav(str(tmp_path / "rir_0.wav"), rir, sr)
    rir_rec = lhotse.Recording.from_file(rir_wav, recording_id="rir_0")
    rir_rs = lhotse.RecordingSet.from_recordings([rir_rec])
    rir_manifest = str(tmp_path / "rir_recordings.jsonl.gz")
    rir_rs.to_file(rir_manifest)

    return speech_cs, speech_path, noise_manifest, rir_manifest


def test_load_lhotse_noise_and_rir_manifests(tmp_path):
    _, _, noise_manifest, rir_manifest = _make_synthetic_manifests(tmp_path)
    noise_cuts = load_lhotse_noise_cuts(noise_manifest, sample_rate=16000)
    rir_recs = load_lhotse_rir_recordings(rir_manifest, sample_rate=16000)
    assert len(noise_cuts) == 1
    assert len(rir_recs) == 1
    assert noise_cuts[0].sampling_rate == 16000
    assert rir_recs[0].sampling_rate == 16000


def test_lhotse_cut_transforms_all_enabled(tmp_path):
    speech_cs, _, noise_manifest, rir_manifest = _make_synthetic_manifests(tmp_path)
    orig_wav = torch.from_numpy(speech_cs[0].load_audio()[0])

    transforms = build_lhotse_cut_transforms(
        sample_rate=16000,
        noise_cuts_path=noise_manifest,
        noise_prob=1.0,
        snr_db_range=(5.0, 10.0),
        rir_recordings_path=rir_manifest,
        rir_prob=1.0,
        speed_perturb_prob=1.0,
        speed_perturb_factors=(0.9,),
        lowpass_prob=1.0,
        lowpass_freq_range=(3500.0, 4500.0),
        volume_perturb_prob=1.0,
        volume_scale_range=(0.8, 1.2),
        seed=42,
    )
    assert len(transforms) == 5

    ds = LhotseCTCDataset(sample_rate=16000, cut_transforms=transforms)
    batch = ds[speech_cs]
    wavs = batch["waveforms"]
    lens = batch["waveform_lengths"]
    assert wavs.shape[0] == 2
    assert torch.isfinite(wavs).all()
    # Speed 0.9x should lengthen audio (~2.0 / 0.9 = 2.22s = ~35555 samples)
    assert int(lens[0].item()) > orig_wav.shape[0]
    assert abs(int(lens[0].item()) - int(16000 * 2.0 / 0.9)) < 100


def test_lhotse_rir_synthetic_fallback_when_no_manifest(tmp_path):
    speech_cs, _, _, _ = _make_synthetic_manifests(tmp_path)
    transforms = build_lhotse_cut_transforms(
        sample_rate=16000,
        rir_recordings_path=None,
        rir_prob=1.0,
        seed=7,
    )
    assert len(transforms) == 1
    out_cs = transforms[0](speech_cs)
    arr = out_cs[0].load_audio()
    assert arr.shape[-1] == speech_cs[0].num_samples
    assert np.isfinite(arr).all()


def test_build_lhotse_dataloader_with_cut_transforms(tmp_path):
    _, speech_path, noise_manifest, rir_manifest = _make_synthetic_manifests(tmp_path)
    transforms = build_lhotse_cut_transforms(
        sample_rate=16000,
        noise_cuts_path=noise_manifest,
        noise_prob=0.8,
        snr_db_range=(0.0, 15.0),
        rir_recordings_path=rir_manifest,
        rir_prob=0.5,
        speed_perturb_prob=0.5,
        lowpass_prob=0.5,
        seed=11,
    )
    loader, _ = build_lhotse_dataloader(
        cuts_path=speech_path,
        sample_rate=16000,
        max_duration=30.0,
        num_buckets=2,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        cut_transforms=transforms,
    )
    batches = list(loader)
    assert len(batches) >= 1
    assert torch.isfinite(batches[0]["waveforms"]).all()


def test_build_lhotse_dataloader_multiprocess_randomized_seed(tmp_path):
    _, speech_path, noise_manifest, rir_manifest = _make_synthetic_manifests(tmp_path)
    transforms = build_lhotse_cut_transforms(
        sample_rate=16000,
        noise_cuts_path=noise_manifest,
        noise_prob=1.0,
        snr_db_range=(0.0, 15.0),
        rir_recordings_path=rir_manifest,
        rir_prob=0.5,
        speed_perturb_prob=0.5,
        lowpass_prob=1.0,
        seed="randomized",
    )
    loader, _ = build_lhotse_dataloader(
        cuts_path=speech_path,
        sample_rate=16000,
        max_duration=30.0,
        num_buckets=2,
        shuffle=False,
        num_workers=1,
        pin_memory=False,
        seed=42,
        cut_transforms=transforms,
    )
    assert loader.worker_init_fn is not None
    batches = list(loader)
    assert len(batches) >= 1
    assert torch.isfinite(batches[0]["waveforms"]).all()


def test_finetune_preset_and_cli_overrides():
    cfg = TrainConfig.finetune()
    assert cfg.optimizer_type == "adamw"
    assert cfg.rir_prob == pytest.approx(0.20)
    assert cfg.speed_perturb_prob == pytest.approx(0.30)
    assert cfg.noise_prob == pytest.approx(0.40)

    args = _parse_args([
        "--preset", "finetune",
        "--musan_cuts_path", "/tmp/musan.jsonl.gz",
        "--rir_recordings_path", "/tmp/rir.jsonl.gz",
        "--noise_prob", "0.45",
        "--snr_min", "2.0",
        "--snr_max", "18.0",
        "--rir_prob", "0.25",
        "--speed_perturb_prob", "0.35",
        "--lowpass_prob", "0.10",
    ])
    out = _apply_cli_overrides(TrainConfig.finetune(), args)
    assert out.musan_cuts_path == "/tmp/musan.jsonl.gz"
    assert out.rir_recordings_path == "/tmp/rir.jsonl.gz"
    assert out.noise_prob == pytest.approx(0.45)
    assert out.snr_db_range == (2.0, 18.0)
    assert out.rir_prob == pytest.approx(0.25)
    assert out.speed_perturb_prob == pytest.approx(0.35)
    assert out.lowpass_prob == pytest.approx(0.10)


def test_prepare_aug_data_cli_help():
    res = subprocess.run(
        [sys.executable, "prepare_aug_data.py", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--musan_dir" in res.stdout
    assert "--rir_dir" in res.stdout
    assert "--download" in res.stdout
    assert "--to_shar" in res.stdout
    assert "--shar_shard_size" in res.stdout
    assert "--musan_chunk_sec" in res.stdout


def test_streaming_shar_rir_and_cutmix_auto_detected_and_bounded(tmp_path):
    sr = 16000
    rng = np.random.default_rng(7)
    _, speech_path, _, _ = _make_synthetic_manifests(tmp_path)

    # Create 4 RIR cuts -> export to Shar (2 shards of 2)
    rir_cuts = []
    for i in range(4):
        rir = np.zeros(int(sr * 0.2), dtype=np.float32)
        rir[0] = 1.0
        rir[200 + i * 100] = 0.3
        wav = _write_wav(str(tmp_path / f"rir_s_{i}.wav"), rir, sr)
        rir_cuts.append(lhotse.Recording.from_file(wav, recording_id=f"rir_s_{i}").to_cut())
    rir_shar_dir = str(tmp_path / "rir_shar")
    rir_info = export_cutset_to_shar(
        lhotse.CutSet.from_cuts(rir_cuts),
        rir_shar_dir,
        shard_size=2,
        audio_format="flac",
        sample_rate=sr,
    )
    assert rir_info["num_cuts"] == 4

    # Create 1 long noise clip (5.0s) -> chunked into 2.0s windows -> Shar
    long_noise = _write_wav(str(tmp_path / "long_noise.wav"), rng.normal(0, 0.05, sr * 5), sr)
    noise_cs = lhotse.CutSet.from_cuts([lhotse.Recording.from_file(long_noise, recording_id="n_long").to_cut()])
    noise_shar_dir = str(tmp_path / "noise_shar")
    noise_info = export_cutset_to_shar(
        noise_cs,
        noise_shar_dir,
        shard_size=2,
        audio_format="flac",
        sample_rate=sr,
        chunk_sec=2.0,
    )
    assert noise_info["num_cuts"] >= 2

    # Auto-detection must pick StreamingReverbWithRIR & StreamingCutMix with lazy empty buffers
    transforms = build_lhotse_cut_transforms(
        sample_rate=sr,
        rir_recordings_path=rir_shar_dir,
        rir_prob=1.0,
        noise_cuts_path=noise_shar_dir,
        noise_prob=1.0,
        snr_db_range=(0.0, 15.0),
        aug_stream_buffer_size=2,
        aug_stream_refresh_every=1,
        seed="randomized",
    )
    assert isinstance(transforms[0], StreamingReverbWithRIR)
    assert isinstance(transforms[1], StreamingCutMix)
    assert transforms[0].stream._buffer == []
    assert transforms[1].stream._buffer == []

    # Verify multi-worker DataLoader works cleanly with seed="randomized"
    loader, _ = build_lhotse_dataloader(
        cuts_path=speech_path,
        sample_rate=sr,
        max_duration=30.0,
        num_buckets=2,
        shuffle=False,
        num_workers=1,
        pin_memory=False,
        seed=42,
        cut_transforms=transforms,
    )
    batches = list(loader)
    assert len(batches) >= 1
    assert torch.isfinite(batches[0]["waveforms"]).all()

    # Verify rolling buffer stays strictly bounded (<= buffer_size=2) across many draws & looping
    for _ in range(10):
        c = transforms[0].stream.sample()
        assert c is not None
        assert len(transforms[0].stream._buffer) <= 2

    # Verify CLI overrides wire aug_stream_* parameters
    args = _parse_args([
        "--preset", "finetune",
        "--aug_stream_buffer_size", "128",
        "--aug_stream_refresh_every", "8",
    ])
    cfg = _apply_cli_overrides(TrainConfig.finetune(), args)
    assert cfg.aug_stream_buffer_size == 128
    assert cfg.aug_stream_refresh_every == 8


def test_export_cutset_to_shar_handles_30ch_rir_as_mono_ch0(tmp_path):
    sr = 16000
    arr = np.zeros((4000, 30), dtype=np.float32)
    arr[0, 0] = 1.0
    arr[500, 0] = 0.4
    arr[100, 1] = 1.0  # different peak on channel 1 to verify no averaging/smearing
    wav = str(tmp_path / "mc30_rir.wav")
    sf.write(wav, arr, sr)
    cs = lhotse.CutSet.from_manifests(
        recordings=lhotse.RecordingSet.from_recordings([lhotse.Recording.from_file(wav, recording_id="mc30")])
    )
    out_dir = str(tmp_path / "mc30_shar")
    info = export_cutset_to_shar(cs, out_dir, shard_size=2, audio_format="flac", sample_rate=sr)
    assert info["num_cuts"] == 1
    loaded = next(iter(lhotse.CutSet.from_shar(in_dir=out_dir)))
    audio = loaded.load_audio()
    assert audio.shape == (1, 4000)
    assert int(np.argmax(np.abs(audio))) == 0
