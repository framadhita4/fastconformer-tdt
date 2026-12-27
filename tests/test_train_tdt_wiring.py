"""Tests for multi-resource CLI, logging, SpecAugment toggle, and checkpoint wiring in `train_tdt`."""

import json
import math
import sys
import types
import wave
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from fastconformer_tdt.augmentation.spec_augment import SpecAugment
from fastconformer_tdt.config import FastConformerTDTConfig, TrainConfig
from fastconformer_tdt.hydra_config import DataConfig
from fastconformer_tdt.training.checkpoint import (
    find_latest_checkpoint,
    list_step_checkpoints,
)
from fastconformer_tdt.training.logging import (
    close_loggers,
    init_loggers,
    log_dev_samples,
    log_metrics,
)
from fastconformer_tdt.training.evaluation import build_val_batches
from fastconformer_tdt.training.runtime import resolve_resume_path
from fastconformer_tdt.training import train_tdt as train_tdt_mod


def _write_test_manifest(tmp_path: Path, name: str, num_samples: int = 4, sr: int = 16000) -> str:
    manifest_path = tmp_path / f"{name}.jsonl"
    rows = []
    for i in range(num_samples):
        wav_path = tmp_path / f"{name}_{i}.wav"
        dur_sec = 1.0 + 0.1 * i
        n = int(dur_sec * sr)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            pcm = bytearray()
            for t in range(n):
                val = int(4000 * math.sin(2.0 * math.pi * 220.0 * t / sr))
                pcm.extend(val.to_bytes(2, byteorder="little", signed=True))
            wf.writeframes(bytes(pcm))
        rows.append(
            json.dumps(
                {
                    "audio_path": str(wav_path),
                    "duration": dur_sec,
                    "text": f"contoh audio {i}",
                    "token_ids": [1, 2, 3, 4],
                }
            )
        )
    manifest_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return str(manifest_path)


def test_init_loggers_respects_train_config_fields(tmp_path: Path):
    model_cfg = FastConformerTDTConfig()
    train_cfg = TrainConfig(
        output_dir=str(tmp_path),
        tensorboard_enabled=True,
        comet_enabled=True,
        comet_project_name="test-proj",
        comet_workspace="test-ws",
    )

    events = {}

    class FakeWriter:
        def __init__(self, log_dir):
            events["tb_dir"] = log_dir
            events["scalars"] = []
            events["flushed"] = 0
            events["closed"] = False

        def add_scalar(self, k, v, step):
            events["scalars"].append((k, v, step))

        def add_text(self, k, v, global_step=0):
            events["tb_text"] = (k, v, global_step)

        def flush(self):
            events["flushed"] += 1

        def close(self):
            events["closed"] = True

    class FakeExperiment:
        url = "https://www.comet.com/test-ws/test-proj/exp-key-123"

        def __init__(self, **kwargs):
            events["comet_kwargs"] = kwargs
            events["metrics"] = []
            events["tags"] = []
            events["texts"] = []
            events["ended"] = False

        def get_key(self):
            return "exp-key-123"

        def log_parameters(self, params):
            events["params_count"] = len(params)

        def add_tags(self, tags):
            events["tags"].extend(tags)

        def log_metrics(self, metrics, step):
            events["metrics"].append((metrics, step))

        def log_text(self, text, step=None, metadata=None):
            events["texts"].append((text, step, metadata))

        def end(self):
            events["ended"] = True

    fake_tb = types.SimpleNamespace(SummaryWriter=FakeWriter)
    fake_comet = types.SimpleNamespace(Experiment=FakeExperiment)

    with (
        patch.dict("os.environ", {"COMET_API_KEY": "fake-key"}),
        patch.dict(sys.modules, {"torch.utils.tensorboard": fake_tb, "comet_ml": fake_comet}),
    ):
        tb_writer, comet_exp = init_loggers(train_cfg, model_cfg, is_main=True, stage_tag="TDT")

    assert tb_writer is not None and comet_exp is not None
    assert events["tb_dir"] == str(tmp_path / "tb")
    assert events["comet_kwargs"]["project_name"] == "test-proj"
    assert events["comet_kwargs"]["workspace"] == "test-ws"
    assert train_cfg.comet_experiment_key == "exp-key-123"
    assert events["params_count"] > 0
    assert "TDT" in events["tags"]

    jsonl_path = str(tmp_path / "metrics.jsonl")
    log_metrics({"train/tdt_loss": 1.25}, step=10, jsonl_path=jsonl_path, tb_writer=tb_writer, comet_exp=comet_exp)
    saved = json.loads((tmp_path / "metrics.jsonl").read_text(encoding="utf-8").strip())
    assert saved == {"step": 10, "train/tdt_loss": 1.25}
    assert events["scalars"] == [("train/tdt_loss", 1.25, 10)]
    assert events["metrics"] == [({"train/tdt_loss": 1.25}, 10)]

    log_dev_samples(
        [{"ref": "Halo 2026!", "hyp": "Halo 2026."}],
        step=10,
        tb_writer=tb_writer,
        comet_exp=comet_exp,
    )
    assert events["tb_text"][0] == "val/dev_samples"
    assert "REF: Halo 2026!" in events["texts"][0][0]
    assert events["texts"][0][1] == 10

    close_loggers(tb_writer=tb_writer, comet_exp=comet_exp)
    assert events["closed"] is True
    assert events["ended"] is True


def test_init_loggers_skips_comet_without_credentials(tmp_path: Path):
    train_cfg = TrainConfig.full(output_dir=str(tmp_path), tensorboard_enabled=False, comet_enabled=True)
    assert TrainConfig.mini_50h().comet_enabled is True
    assert TrainConfig.full().comet_enabled is True
    assert TrainConfig.overfit().comet_enabled is False

    with (
        patch.dict("os.environ", {"COMET_API_KEY": ""}, clear=False),
        patch("fastconformer_tdt.training.logging.os.path.isfile", return_value=False),
    ):
        tb_writer, comet_exp = init_loggers(train_cfg, FastConformerTDTConfig(), is_main=True)
    assert tb_writer is None
    assert comet_exp is None


def test_spec_augment_set_enabled():
    torch.manual_seed(0)
    aug = SpecAugment(freq_mask_max=10, freq_mask_skip_prob=0.0, time_mask_max=5)
    aug.train()
    static = torch.ones(2, 20, 16)
    delta = torch.ones(2, 20, 16)

    aug.set_enabled(False)
    s_out, d_out = aug(static, delta)
    assert torch.equal(s_out, static)
    assert torch.equal(d_out, delta)

    aug.set_enabled(True)
    s_out2, d_out2 = aug(static, delta)
    assert s_out2.sum().item() < static.sum().item()
    assert torch.equal(s_out2, d_out2)


def test_multi_resource_cli_and_dataloader_wiring():
    args = train_tdt_mod._parse_args(
        [
            "--preset",
            "full",
            "--lhotse_shar_dir",
            "hf://org/ds-a/train",
            "hf://org/ds-b/train[0:10]",
            "--lhotse_shar_dir",
            "/local/shar1,/local/shar2",
            "--val_lhotse_shar_dir",
            "hf://org/ds-a/val",
            "/local/val",
            "--corpus_weights",
            "1.0,2.0,1.0,0.5",
            "--balance_alpha",
            "0.7",
            "--comet",
            "--comet_project",
            "tdt-id",
            "--no-tensorboard",
            "--resume_from",
            "auto",
        ]
    )
    cfg = TrainConfig.full()
    train_tdt_mod._apply_cli_overrides(cfg, args)

    assert cfg.lhotse_shar_dir == "hf://org/ds-a/train,hf://org/ds-b/train[0:10],/local/shar1,/local/shar2"
    assert cfg.val_lhotse_shar_dir == "hf://org/ds-a/val,/local/val"
    assert cfg.corpus_weights == "1.0,2.0,1.0,0.5"
    assert cfg.balance_alpha == 0.7
    assert cfg.comet_enabled is True
    assert cfg.comet_project_name == "tdt-id"
    assert cfg.tensorboard_enabled is False
    assert cfg.resume_from == "auto"

    captured = {}

    def fake_build_loader(**kwargs):
        captured.update(kwargs)
        return "loader", "sampler"

    with patch.object(train_tdt_mod, "build_lhotse_dataloader", side_effect=fake_build_loader):
        res = train_tdt_mod._build_train_loader(FastConformerTDTConfig(), cfg, tokenizer=None, rank=0, world_size=1)
    assert res == ("loader", "sampler")
    assert captured["shar_dir"] == cfg.lhotse_shar_dir
    assert captured["corpus_weights"] == "1.0,2.0,1.0,0.5"
    assert captured["balance_alpha"] == 0.7


def test_hydra_data_config_has_corpus_weights():
    d = DataConfig(corpus_weights="1.0,2.0")
    assert d.corpus_weights == "1.0,2.0"
    assert TrainConfig().corpus_weights is None


def test_chunked_tdt_backward_matches_unchunked_grads():
    import contextlib
    from fastconformer_tdt.models.tdt import FastConformerTDT

    torch.manual_seed(0)
    model_cfg = FastConformerTDTConfig(
        num_layers=2,
        hidden_dim=32,
        num_heads=2,
        head_dim=16,
        conv_kernel_size=5,
        pred_dim=32,
        pred_num_layers=2,
        pred_num_heads=2,
        pred_head_dim=16,
        gdn_g_rank=8,
        joint_dim=32,
        vocab_size=32,
        attention_block_size=16,
        pred_attn_window_size=8,
        block_dropout=0.0,
        ffn_hidden_dropout=0.0,
        output_dropout=0.0,
        joint_dropout=0.0,
    )
    feats = torch.randn(5, 24, model_cfg.input_dim)
    feat_lens = torch.tensor([24, 18, 12, 20, 10], dtype=torch.long)
    targets = torch.randint(1, model_cfg.vocab_size, (5, 7), dtype=torch.long)
    tgt_lens = torch.tensor([7, 4, 2, 5, 3], dtype=torch.long)

    class _FakeScaled:
        def __init__(self, tensor, scale):
            self._t = tensor * scale

        def backward(self):
            self._t.backward()

    class _FakeScaler:
        def __init__(self, scale):
            self._scale = scale

        def scale(self, loss):
            return _FakeScaled(loss, self._scale)

    class _FakeFabric:
        def __init__(self, scale=None):
            self.sync_flags = []
            self.strategy = types.SimpleNamespace(
                precision=types.SimpleNamespace(
                    scaler=_FakeScaler(scale) if scale is not None else None,
                    forward_context=contextlib.nullcontext,
                )
            )

        @contextlib.contextmanager
        def no_backward_sync(self, module, enabled=True):
            self.sync_flags.append(bool(enabled))
            yield

        def backward(self, loss):
            scaler = self.strategy.precision.scaler
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

    for reduction in ("mean", "sum"):
        ref_model = FastConformerTDT(model_cfg)
        ref_out = ref_model.compute_loss(
            feats, feat_lens, targets, tgt_lens, tdt_chunk_size=None, reduction=reduction
        )
        ref_loss = ref_out["loss"] / 3.0
        ref_loss.backward()
        ref_grads = {
            name: p.grad.detach().clone()
            for name, p in ref_model.named_parameters()
            if p.grad is not None
        }

        for chunk_size in (1, 2):
            chk_model = FastConformerTDT(model_cfg)
            chk_model.load_state_dict(ref_model.state_dict())
            fabric = _FakeFabric(scale=None)
            chk_loss = train_tdt_mod._forward_backward_tdt_chunked(
                fabric=fabric,
                model=chk_model,
                feats=feats,
                feat_lens=feat_lens,
                targets=targets,
                tgt_lens=tgt_lens,
                tdt_chunk_size=chunk_size,
                reduction=reduction,
                grad_accum=3,
                is_no_sync=False,
            )
            assert abs(chk_loss - float(ref_loss.item())) < 1e-5
            # Intermediate chunks must stay no_sync=True; last chunk and enc/dec backward sync (False).
            assert fabric.sync_flags[-2:] == [False, False]
            assert all(flag is True for flag in fabric.sync_flags[:-2])
            for name, ref_g in ref_grads.items():
                chk_g = dict(chk_model.named_parameters())[name].grad
                assert chk_g is not None, f"Missing grad for {name}"
                assert torch.allclose(chk_g, ref_g, atol=1e-4, rtol=1e-4), f"Grad mismatch for {name}"

    # Verify GradScaler scale factor propagates equally to encoder, decoder, and joint params.
    scaled_model = FastConformerTDT(model_cfg)
    scaled_model.load_state_dict(ref_model.state_dict())
    scale_factor = 16.0
    fabric_scaled = _FakeFabric(scale=scale_factor)
    train_tdt_mod._forward_backward_tdt_chunked(
        fabric=fabric_scaled,
        model=scaled_model,
        feats=feats,
        feat_lens=feat_lens,
        targets=targets,
        tgt_lens=tgt_lens,
        tdt_chunk_size=2,
        reduction="sum",
        grad_accum=3,
        is_no_sync=False,
    )
    for name, ref_g in ref_grads.items():
        chk_g = dict(scaled_model.named_parameters())[name].grad
        assert chk_g is not None, f"Missing scaled grad for {name}"
        assert torch.allclose(chk_g, ref_g * scale_factor, atol=1e-3, rtol=1e-4), (
            f"Scaled grad mismatch for {name}"
        )


def test_missing_data_sources_fail_fast():
    model_cfg = FastConformerTDTConfig(vocab_size=32)
    train_cfg = TrainConfig.mini_50h()
    with pytest.raises(ValueError, match="No training data source configured"):
        train_tdt_mod._build_train_loader(model_cfg, train_cfg, tokenizer=None, rank=0, world_size=1)
    with pytest.raises(ValueError, match="No validation data source configured"):
        build_val_batches(model_cfg, train_cfg, tokenizer=None)


def test_train_tdt_cpu_smoke_and_resume(tmp_path: Path):
    train_manifest = _write_test_manifest(tmp_path, "train", num_samples=4)
    val_manifest = _write_test_manifest(tmp_path, "val", num_samples=2)
    model_cfg = FastConformerTDTConfig(
        num_layers=2,
        hidden_dim=32,
        num_heads=2,
        head_dim=16,
        conv_kernel_size=5,
        pred_dim=32,
        pred_num_layers=4,
        pred_num_heads=2,
        pred_head_dim=16,
        gdn_g_rank=8,
        joint_dim=32,
        vocab_size=32,
        attention_block_size=16,
        pred_attn_window_size=8,
    )
    train_cfg = TrainConfig.overfit(
        output_dir=str(tmp_path / "run"),
        manifest_path=train_manifest,
        val_manifest_path=val_manifest,
        num_workers=0,
        device="cpu",
        use_amp=False,
        amp_dtype="fp32",
        total_steps=2,
        overfit_batch_size=2,
        log_every_steps=1,
        eval_every_steps=1,
        save_every_steps=1,
        max_checkpoints=2,
        val_max_samples=2,
        tensorboard_enabled=False,
        comet_enabled=False,
        resume_from="auto",
        warmup_steps=1,
        anneal_steps=2,
        tdt_chunk_size=1,
    )
    run_dir = tmp_path / "run"
    train_cfg.total_steps = 3
    last_ckpt = train_tdt_mod.train_tdt(model_cfg, train_cfg)
    assert Path(last_ckpt).exists()
    assert (run_dir / "best.pt").exists()
    assert [s for s, _ in list_step_checkpoints(str(run_dir))] == [2, 3]

    lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    parsed = [json.loads(line) for line in lines]
    assert any("train/tdt_loss" in r and "train/utts_per_sec" in r for r in parsed)
    assert any("val/pnc_wer" in r and "val/best_pnc_wer" in r for r in parsed)

    # Delete last.pt to verify auto-resume falls back to highest step_*.pt checkpoint
    (run_dir / "last.pt").unlink()
    assert find_latest_checkpoint(str(run_dir)) == str(run_dir / "step_000003.pt")
    assert resolve_resume_path(str(run_dir), "auto") == str(run_dir / "step_000003.pt")

    train_cfg.total_steps = 4
    train_tdt_mod.train_tdt(model_cfg, train_cfg)
    assert (run_dir / "last.pt").exists()
    assert [s for s, _ in list_step_checkpoints(str(run_dir))] == [3, 4]
    lines_after = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    steps = [json.loads(line)["step"] for line in lines_after]
    assert 4 in steps


def test_resume_data_seed_rotation_and_cli_seed():
    assert train_tdt_mod._resolve_resume_data_seed(
        base_seed=42, start_step=0, resume_count=0, has_sampler_state=False, mode="full"
    ) == 42
    assert train_tdt_mod._resolve_resume_data_seed(
        base_seed=42, start_step=60000, resume_count=1, has_sampler_state=False, mode="full"
    ) == 60043
    assert train_tdt_mod._resolve_resume_data_seed(
        base_seed=42, start_step=62000, resume_count=2, has_sampler_state=False, mode="full"
    ) == 62044
    # Preserves base_seed when sampler state is restored or in overfit mode.
    assert train_tdt_mod._resolve_resume_data_seed(
        base_seed=42, start_step=60000, resume_count=1, has_sampler_state=True, mode="full"
    ) == 42
    assert train_tdt_mod._resolve_resume_data_seed(
        base_seed=42, start_step=100, resume_count=1, has_sampler_state=False, mode="overfit"
    ) == 42

    args = train_tdt_mod._parse_args(["--preset", "full", "--seed", "123"])
    cfg = TrainConfig.full()
    train_tdt_mod._apply_cli_overrides(cfg, args)
    assert cfg.seed == 123

    captured = {}

    def fake_build_loader(**kwargs):
        captured.update(kwargs)
        return "loader", "sampler"

    cfg.lhotse_shar_dir = "hf://org/ds/train"
    with patch.object(train_tdt_mod, "build_lhotse_dataloader", side_effect=fake_build_loader):
        train_tdt_mod._build_train_loader(
            FastConformerTDTConfig(), cfg, tokenizer=None, rank=0, world_size=1, seed_override=60043
        )
    assert captured["seed"] == 60043


def test_extract_sampler_state_dict_warns_once_for_constrained_sampler():
    from fastconformer_tdt.training.checkpoint import extract_sampler_state_dict

    class FakeConstrainedSampler:
        constraint = object()

        def state_dict(self):
            raise AssertionError("should not be called when constraint is set")

        def load_state_dict(self, sd):
            pass

    sampler = FakeConstrainedSampler()
    logs = []
    with patch("fastconformer_tdt.training.checkpoint.log", side_effect=logs.append):
        assert extract_sampler_state_dict(sampler, is_main=True) is None
        assert extract_sampler_state_dict(sampler, is_main=True) is None
    assert len(logs) == 1
    assert "skipping sampler state_dict" in logs[0]


def test_resume_from_legacy_checkpoint_without_sampler_or_extra_state(tmp_path: Path):
    train_manifest = _write_test_manifest(tmp_path, "train", num_samples=4)
    val_manifest = _write_test_manifest(tmp_path, "val", num_samples=2)
    model_cfg = FastConformerTDTConfig(
        num_layers=2,
        hidden_dim=32,
        num_heads=2,
        head_dim=16,
        conv_kernel_size=5,
        pred_dim=32,
        pred_num_layers=4,
        pred_num_heads=2,
        pred_head_dim=16,
        gdn_g_rank=8,
        joint_dim=32,
        vocab_size=32,
        attention_block_size=16,
        pred_attn_window_size=8,
    )
    run_dir = tmp_path / "legacy_run"
    base_cfg = TrainConfig.mini_50h(
        output_dir=str(run_dir),
        manifest_path=train_manifest,
        val_manifest_path=val_manifest,
        num_workers=0,
        device="cpu",
        use_amp=False,
        amp_dtype="fp32",
        total_steps=2,
        max_batch_duration_sec=2.0,
        grad_accum_steps=1,
        log_every_steps=1,
        eval_every_steps=2,
        save_every_steps=2,
        max_checkpoints=2,
        val_max_samples=2,
        tensorboard_enabled=False,
        comet_enabled=False,
        resume_from="auto",
        warmup_steps=1,
        anneal_steps=4,
        tdt_chunk_size=1,
        seed=42,
    )
    last_ckpt = train_tdt_mod.train_tdt(model_cfg, base_cfg)

    # Strip sampler state and new metadata to mimic a pre-patch checkpoint.
    raw = torch.load(last_ckpt, map_location="cpu", weights_only=False)
    for k in (
        "sampler_state_dict",
        "resume_count",
        "data_seed",
        "cumulative_audio_sec",
        "epoch_audio_sec",
        "epoch_batches",
    ):
        raw.pop(k, None)
    torch.save(raw, last_ckpt)

    # Resume should load cleanly, rotate data_seed (42 + 2 + 1 = 45), and persist new tracking keys.
    base_cfg.total_steps = 4
    train_tdt_mod.train_tdt(model_cfg, base_cfg)

    resumed_ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=False)
    assert resumed_ckpt["global_step"] == 4
    assert resumed_ckpt["resume_count"] == 1
    assert resumed_ckpt["data_seed"] == 45
    assert resumed_ckpt["cumulative_audio_sec"] > 0.0
    assert resumed_ckpt["epoch_batches"] >= 1

    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    step3_train = [r for r in rows if r["step"] == 3 and "train/data_seed" in r]
    assert step3_train and step3_train[-1]["train/data_seed"] == 45.0


def test_finetune_weights_only_init_and_resume_fallback(tmp_path: Path):
    from fastconformer_tdt.models.tdt import FastConformerTDT

    train_manifest = _write_test_manifest(tmp_path, "train", num_samples=4)
    val_manifest = _write_test_manifest(tmp_path, "val", num_samples=2)
    model_cfg = FastConformerTDTConfig(
        num_layers=2,
        hidden_dim=32,
        num_heads=2,
        head_dim=16,
        conv_kernel_size=5,
        pred_dim=32,
        pred_num_layers=4,
        pred_num_heads=2,
        pred_head_dim=16,
        gdn_g_rank=8,
        joint_dim=32,
        vocab_size=32,
        attention_block_size=16,
        pred_attn_window_size=8,
    )
    torch.manual_seed(7)
    src_model = FastConformerTDT(model_cfg)
    avg_path = tmp_path / "avg_last3.pt"
    torch.save(
        {
            "model_state_dict": {f"module.{k}": v.detach().clone() for k, v in src_model.state_dict().items()},
            "model_config": model_cfg,
            "train_config": TrainConfig.full(comet_experiment_key="old-exp-key"),
            "global_step": 87000,
            "best_val_wer": 0.12,
            "epoch": 5,
        },
        avg_path,
    )

    common_kwargs = dict(
        manifest_path=train_manifest,
        val_manifest_path=val_manifest,
        num_workers=0,
        device="cpu",
        use_amp=False,
        amp_dtype="fp32",
        total_steps=2,
        max_batch_duration_sec=2.0,
        grad_accum_steps=1,
        log_every_steps=1,
        eval_every_steps=2,
        save_every_steps=2,
        max_checkpoints=2,
        val_max_samples=2,
        tensorboard_enabled=False,
        comet_enabled=False,
        warmup_steps=1,
        anneal_steps=2,
        tdt_chunk_size=1,
        seed=42,
    )

    # 1) Explicit init_from starts fresh at step 0 without inheriting old global_step or comet_experiment_key.
    ft_init_dir = tmp_path / "ft_init"
    init_cfg = TrainConfig.finetune(
        output_dir=str(ft_init_dir),
        init_from=str(avg_path),
        resume_from=None,
        **common_kwargs,
    )
    last_ckpt = train_tdt_mod.train_tdt(model_cfg, init_cfg)
    saved = torch.load(last_ckpt, map_location="cpu", weights_only=False)
    assert saved["global_step"] == 2
    assert saved["resume_count"] == 0
    assert saved["train_config"].comet_experiment_key is None
    assert "optimizer_state_dict" in saved

    # 2) Passing avg_last3.pt via resume_from in finetune mode falls back cleanly to weights-only init.
    ft_fallback_dir = tmp_path / "ft_fallback"
    fb_cfg = TrainConfig.finetune(
        output_dir=str(ft_fallback_dir),
        resume_from=str(avg_path),
        **common_kwargs,
    )
    fb_last = train_tdt_mod.train_tdt(model_cfg, fb_cfg)
    fb_saved = torch.load(fb_last, map_location="cpu", weights_only=False)
    assert fb_saved["global_step"] == 2
    assert fb_saved["resume_count"] == 0
    assert fb_saved["train_config"].comet_experiment_key is None

    # 3) Non-finetune mode still fails loudly with a helpful message mentioning init_from.
    full_cfg = TrainConfig.full(
        output_dir=str(tmp_path / "full_fail"),
        resume_from=str(avg_path),
        **common_kwargs,
    )
    with pytest.raises(KeyError, match="init_from"):
        train_tdt_mod.train_tdt(model_cfg, full_cfg)
