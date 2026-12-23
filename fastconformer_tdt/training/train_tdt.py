"""Lightning Fabric DDP training entrypoint for FastConformer-TDT (~48.42M, fp16)."""

import argparse
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from fastconformer_tdt.config import FastConformerTDTConfig, TrainConfig
from fastconformer_tdt.data.collate import collate_tdt_batch
from fastconformer_tdt.data.datasets import ManifestDataset, SyntheticSmokeDataset
from fastconformer_tdt.data.lhotse import build_lhotse_dataloader, has_lhotse_source
from fastconformer_tdt.data.samplers import BalancedDurationBatchSampler
from fastconformer_tdt.data.streaming import WebDatasetTarStreamDataset
from fastconformer_tdt.models.tdt import FastConformerTDT
from fastconformer_tdt.preprocessing.audio import load_audio_bank
from fastconformer_tdt.preprocessing.text import IndonesianBPETokenizer
from fastconformer_tdt.training.checkpoint import load_checkpoint, save_checkpoint
from fastconformer_tdt.training.evaluation import build_val_batches, evaluate_validation
from fastconformer_tdt.training.logging import close_loggers, init_loggers, log_dev_samples, log_metrics
from fastconformer_tdt.training.optim import build_optimizer_and_scheduler
from fastconformer_tdt.training.runtime import (
    build_frontend,
    create_fabric,
    enable_line_buffering,
    format_duration,
    launch_fabric,
    log,
    resolve_resume_path,
    unwrap_module,
)


def _join_multi_specs(raw_specs: Optional[Sequence[Any]]) -> Optional[str]:
    """Flatten repeated / nested / comma-separated CLI path or URI arguments into a CSV string."""
    if not raw_specs:
        return None
    out: List[str] = []
    for entry in raw_specs:
        items = [entry] if isinstance(entry, str) else list(entry)
        for item in items:
            for part in str(item).split(","):
                part = part.strip()
                if part:
                    out.append(part)
    return ",".join(out) if out else None


def _build_train_loader(
    model_cfg: FastConformerTDTConfig,
    train_cfg: TrainConfig,
    tokenizer: Optional[IndonesianBPETokenizer],
    rank: int,
    world_size: int,
) -> Tuple[DataLoader, Optional[Any]]:
    noise_bank = (
        load_audio_bank(train_cfg.noise_bank_path, target_sr=model_cfg.sample_rate)
        if train_cfg.noise_bank_path
        else []
    )
    if has_lhotse_source(train_cfg, val=False):
        return build_lhotse_dataloader(
            cuts_path=train_cfg.lhotse_cuts_path,
            recordings_path=train_cfg.lhotse_recordings_path,
            supervisions_path=train_cfg.lhotse_supervisions_path,
            shar_dir=train_cfg.lhotse_shar_dir,
            sample_rate=model_cfg.sample_rate,
            max_duration=train_cfg.max_batch_duration_sec,
            min_duration_sec=train_cfg.min_duration_sec,
            max_duration_sec=train_cfg.max_duration_sec,
            filter_ctc_invalid=False,
            tokenizer=tokenizer,
            noise_prob=train_cfg.noise_prob,
            noise_snr_range=train_cfg.snr_db_range,
            noise_bank=noise_bank,
            shuffle=True,
            shuffle_shards=True,
            num_workers=train_cfg.num_workers,
            pin_memory=torch.cuda.is_available(),
            rank=rank,
            world_size=world_size,
            seed=train_cfg.seed,
            text_mode=train_cfg.text_mode,
            numbers_to_words=train_cfg.numbers_to_words,
            balance_alpha=train_cfg.balance_alpha,
            corpus_weights=train_cfg.corpus_weights,
        )

    if train_cfg.shard_urls:
        ds = WebDatasetTarStreamDataset(
            shard_urls=train_cfg.shard_urls,
            sample_rate=model_cfg.sample_rate,
            max_batch_duration_sec=train_cfg.max_batch_duration_sec,
            min_duration_sec=train_cfg.min_duration_sec,
            max_duration_sec=train_cfg.max_duration_sec,
            filter_ctc_invalid=False,
            tokenizer=tokenizer,
            noise_prob=train_cfg.noise_prob,
            noise_snr_range=train_cfg.snr_db_range,
            text_mode=train_cfg.text_mode,
            numbers_to_words=train_cfg.numbers_to_words,
            rank=rank,
            world_size=world_size,
            seed=train_cfg.seed,
            infinite=True,
        )
        return (
            DataLoader(
                ds,
                batch_size=None,
                num_workers=train_cfg.num_workers,
                pin_memory=torch.cuda.is_available(),
            ),
            ds,
        )

    if train_cfg.manifest_path:
        ds = ManifestDataset(
            manifest_path=train_cfg.manifest_path,
            sample_rate=model_cfg.sample_rate,
            min_duration_sec=train_cfg.min_duration_sec,
            max_duration_sec=train_cfg.max_duration_sec,
            tokenizer=tokenizer,
            text_mode=train_cfg.text_mode,
            numbers_to_words=train_cfg.numbers_to_words,
            noise_prob=train_cfg.noise_prob,
            noise_snr_range=train_cfg.snr_db_range,
            noise_bank=noise_bank,
        )
        sampler = BalancedDurationBatchSampler(
            records=ds.records,
            max_batch_duration_sec=train_cfg.max_batch_duration_sec,
            alpha=train_cfg.balance_alpha,
            seed=train_cfg.seed,
            rank=rank,
            world_size=world_size,
        )
        return (
            DataLoader(
                ds,
                batch_sampler=sampler,
                collate_fn=collate_tdt_batch,
                num_workers=train_cfg.num_workers,
            ),
            sampler,
        )

    # Synthetic smoke fallback (used for Gate 2 CPU/offline tests)
    ds = SyntheticSmokeDataset(
        num_samples=max(8, train_cfg.overfit_batch_size * 2),
        ctc_vocab_size=model_cfg.vocab_size,
        sample_rate=model_cfg.sample_rate,
        noise_prob=train_cfg.noise_prob,
    )
    return DataLoader(ds, batch_size=train_cfg.overfit_batch_size, collate_fn=collate_tdt_batch), None


def _run_training(
    fabric: Any,
    model_cfg: FastConformerTDTConfig,
    train_cfg: TrainConfig,
) -> str:
    is_main = fabric.is_global_zero
    device = fabric.device
    rank = int(fabric.global_rank)
    world_size = int(fabric.world_size)
    os.makedirs(train_cfg.output_dir, exist_ok=True)

    fabric.seed_everything(train_cfg.seed + rank)

    tokenizer: Optional[IndonesianBPETokenizer] = None
    if train_cfg.tokenizer_path:
        tokenizer = IndonesianBPETokenizer(train_cfg.tokenizer_path, blank_id=model_cfg.blank_id)

    model = FastConformerTDT(model_cfg)
    frontend, spec_aug = build_frontend(
        model_cfg,
        train_cfg,
        device=device,
        include_spec_augment=(train_cfg.mode != "overfit" and train_cfg.spec_augment_enabled),
    )

    total_params = sum(p.numel() for p in model.parameters())
    if is_main:
        precision_label = getattr(
            getattr(fabric.strategy, "precision", None),
            "precision",
            train_cfg.amp_dtype,
        )
        log(
            f"[TDT] Model initialized: {total_params:,} params ({total_params/1e6:.2f}M) | "
            f"opt={train_cfg.optimizer_type} (muon_decoder={train_cfg.muon_decoder}) | "
            f"mode={train_cfg.mode} | precision={precision_label} | world_size={world_size}"
        )
        if train_cfg.lhotse_shar_dir:
            log(
                f"[TDT] Lhotse Shar source(s): {train_cfg.lhotse_shar_dir} | "
                f"balance_alpha={train_cfg.balance_alpha} | corpus_weights={train_cfg.corpus_weights}"
            )
        elif train_cfg.shard_urls:
            log(f"[TDT] WebDataset tar stream source(s): {train_cfg.shard_urls}")
        elif train_cfg.lhotse_cuts_path:
            log(f"[TDT] Lhotse CutSet source(s): {train_cfg.lhotse_cuts_path}")

    total_steps = train_cfg.total_steps
    if total_steps is None:
        total_steps = (
            train_cfg.overfit_steps
            if train_cfg.mode == "overfit"
            else (train_cfg.warmup_steps + train_cfg.anneal_steps)
        )

    optimizer, scheduler = build_optimizer_and_scheduler(
        model,
        initial_lr=train_cfg.initial_lr,
        max_lr=train_cfg.max_lr,
        final_lr=train_cfg.final_lr,
        warmup_steps=train_cfg.warmup_steps,
        anneal_steps=max(1, total_steps - train_cfg.warmup_steps),
        weight_decay=train_cfg.weight_decay,
        adamw_betas=train_cfg.adamw_betas,
        adamw_eps=train_cfg.adamw_eps,
        anneal_strategy=train_cfg.anneal_strategy,
        warmup_strategy=train_cfg.warmup_strategy,
        optimizer_type=train_cfg.optimizer_type,
        muon_lr=train_cfg.muon_lr,
        muon_momentum=train_cfg.muon_momentum,
        muon_nesterov=train_cfg.muon_nesterov,
        muon_polar_express_steps=train_cfg.muon_polar_express_steps,
        muon_adjust_lr=train_cfg.muon_adjust_lr,
        muon_weight_decay=train_cfg.muon_weight_decay,
        muon_decoder=train_cfg.muon_decoder,
    )

    model, optimizer = fabric.setup(model, optimizer)
    train_loader, sampler = _build_train_loader(model_cfg, train_cfg, tokenizer, rank, world_size)
    val_batches = build_val_batches(model_cfg, train_cfg, tokenizer=tokenizer) if is_main else []

    start_step = 0
    best_metric = float("inf")
    resume_path = resolve_resume_path(train_cfg.output_dir, train_cfg.resume_from)
    if resume_path and os.path.isfile(resume_path):
        state: Dict[str, Any] = {
            "model_state_dict": model,
            "optimizer_state_dict": optimizer,
            "scheduler_state_dict": scheduler,
        }
        precision_plugin = fabric.strategy.precision
        if hasattr(precision_plugin, "state_dict") and precision_plugin.state_dict():
            state["precision_state_dict"] = precision_plugin
        ckpt = load_checkpoint(fabric, resume_path, state=state, strict=True)
        start_step = int(ckpt.get("global_step", ckpt.get("step", 0)))
        best_metric = float(ckpt.get("best_val_wer", best_metric))
        prev_train_cfg = ckpt.get("train_config")
        if (
            not train_cfg.comet_experiment_key
            and prev_train_cfg is not None
            and getattr(prev_train_cfg, "comet_experiment_key", None)
        ):
            train_cfg.comet_experiment_key = prev_train_cfg.comet_experiment_key
        sampler_state = ckpt.get("sampler_state_dict")
        if sampler_state is not None and sampler is not None and hasattr(sampler, "load_state_dict"):
            try:
                sampler.load_state_dict(sampler_state)
            except Exception as exc:
                if is_main:
                    log(f"[TDT WARNING] Could not restore sampler state ({exc}); continuing from step {start_step}.")
        if is_main:
            log(f"[TDT] Resumed from {resume_path} at step {start_step} (best_val_wer={best_metric:.4f})")

    tb_writer, comet_exp = init_loggers(train_cfg, model_cfg, is_main=is_main, stage_tag="TDT")
    if comet_exp is not None and hasattr(comet_exp, "log_parameter"):
        comet_exp.log_parameter("model/total_params", total_params)
    jsonl_path = os.path.join(train_cfg.output_dir, "metrics.jsonl")
    last_ckpt_path = os.path.join(train_cfg.output_dir, "last.pt")
    best_ckpt_path = os.path.join(train_cfg.output_dir, "best.pt")

    if spec_aug is not None and train_cfg.spec_augment_warmup_steps > 0 and start_step == 0:
        spec_aug.set_enabled(False)

    data_iter = iter(train_loader)
    fixed_batch: Optional[Dict[str, Any]] = None
    if train_cfg.mode == "overfit":
        fixed_batch = next(data_iter)

    grad_accum = max(1, int(train_cfg.grad_accum_steps))
    model.train()
    frontend.train()
    t0 = time.monotonic()
    interval_t0 = t0
    interval_steps = 0
    interval_audio_sec = 0.0

    step = start_step
    try:
        while step < total_steps:
            if spec_aug is not None and train_cfg.spec_augment_warmup_steps > 0:
                spec_aug.set_enabled(step >= train_cfg.spec_augment_warmup_steps)

            optimizer.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            step_audio_sec = 0.0

            for accum_idx in range(grad_accum):
                if fixed_batch is not None:
                    batch = fixed_batch
                else:
                    try:
                        batch = next(data_iter)
                    except StopIteration:
                        data_iter = iter(train_loader)
                        batch = next(data_iter)

                wavs = batch["waveforms"].to(device, non_blocking=True)
                wav_lens = batch["waveform_lengths"].to(device, non_blocking=True)
                targets = batch["targets"].to(device, non_blocking=True)
                tgt_lens = batch["target_lengths"].to(device, non_blocking=True)
                step_audio_sec += float(wav_lens.sum().item()) / float(model_cfg.sample_rate)

                is_no_sync = accum_idx < grad_accum - 1
                with fabric.no_backward_sync(model, enabled=is_no_sync):
                    feats, feat_lens = frontend(wavs, wav_lens)
                    out = unwrap_module(model).compute_loss(
                        feats,
                        feat_lens,
                        targets,
                        tgt_lens,
                        tdt_chunk_size=train_cfg.tdt_chunk_size,
                        reduction=train_cfg.tdt_reduction,
                    )
                    loss = out["loss"] / float(grad_accum)
                    fabric.backward(loss)
                    step_loss_val += float(loss.item())

            grad_norm_val: Optional[float] = None
            if train_cfg.grad_clip_norm and train_cfg.grad_clip_norm > 0.0:
                gn = fabric.clip_gradients(model, optimizer, max_norm=train_cfg.grad_clip_norm)
                if gn is not None:
                    grad_norm_val = float(gn.item()) if torch.is_tensor(gn) else float(gn)

            optimizer.step()
            scheduler.step()
            step += 1
            interval_steps += 1
            interval_audio_sec += step_audio_sec

            if is_main and (step % train_cfg.log_every_steps == 0 or step == 1 or step == total_steps):
                now = time.monotonic()
                elapsed = max(1e-6, now - t0)
                dt = max(1e-6, now - interval_t0)
                steps_per_sec = interval_steps / dt
                audio_sec_per_step = interval_audio_sec / float(max(1, interval_steps))
                steps_done = max(1, step - start_step)
                eta = (total_steps - step) * (elapsed / steps_done)
                lr_now = float(optimizer.param_groups[0]["lr"])
                gn_str = f" gnorm={grad_norm_val:.2f}" if grad_norm_val is not None else ""
                log(
                    f"[step {step:>6d}/{total_steps}] tdt_loss={step_loss_val:.4f}"
                    f"{gn_str} lr={lr_now:.2e} {steps_per_sec:.2f} step/s "
                    f"audio={audio_sec_per_step:.1f}s/step "
                    f"elapsed={format_duration(elapsed)} eta={format_duration(eta)}"
                )
                scalar_train: Dict[str, float] = {
                    "train/tdt_loss": step_loss_val,
                    "train/lr": lr_now,
                    "train/steps_per_sec": steps_per_sec,
                    "train/audio_sec_per_step": audio_sec_per_step,
                }
                if grad_norm_val is not None:
                    scalar_train["train/grad_norm"] = grad_norm_val
                log_metrics(
                    scalar_train,
                    step=step,
                    jsonl_path=jsonl_path,
                    tb_writer=tb_writer,
                    comet_exp=comet_exp,
                )
                interval_t0 = now
                interval_steps = 0
                interval_audio_sec = 0.0

            if step % train_cfg.eval_every_steps == 0 or step == total_steps:
                is_best = False
                if is_main and val_batches:
                    val_metrics = evaluate_validation(
                        model=model,
                        frontend=frontend,
                        val_batches=val_batches,
                        tokenizer=tokenizer,
                        device=device,
                        durations=model_cfg.durations,
                        tdt_chunk_size=train_cfg.tdt_chunk_size,
                        num_samples_to_print=train_cfg.num_dev_samples_to_print,
                        is_main=True,
                    )
                    dur_str = " ".join(f"d{k}:{v:.2f}" for k, v in val_metrics["duration_hist"].items())
                    log(
                        f"  [VAL step {step}] loss={val_metrics['tdt_loss']:.4f} "
                        f"pnc_wer={val_metrics['pnc_wer']:.4f} norm_wer={val_metrics['norm_wer']:.4f} "
                        f"pnc_cer={val_metrics['pnc_cer']:.4f} norm_cer={val_metrics['norm_cer']:.4f} "
                        f"blank={val_metrics['blank_ratio']:.3f} mean_d={val_metrics['mean_duration']:.2f} [{dur_str}]"
                    )
                    scalar_log = {
                        "val/tdt_loss": val_metrics["tdt_loss"],
                        "val/pnc_wer": val_metrics["pnc_wer"],
                        "val/norm_wer": val_metrics["norm_wer"],
                        "val/pnc_cer": val_metrics["pnc_cer"],
                        "val/norm_cer": val_metrics["norm_cer"],
                        "val/blank_ratio": val_metrics["blank_ratio"],
                        "val/mean_duration": val_metrics["mean_duration"],
                    }
                    for k, v in val_metrics["duration_hist"].items():
                        scalar_log[f"val/dur_frac_{k}"] = v
                    if val_metrics["pnc_wer"] < best_metric:
                        best_metric = float(val_metrics["pnc_wer"])
                        is_best = True
                    scalar_log["val/best_pnc_wer"] = best_metric
                    log_metrics(
                        scalar_log,
                        step=step,
                        jsonl_path=jsonl_path,
                        tb_writer=tb_writer,
                        comet_exp=comet_exp,
                    )
                    log_dev_samples(
                        val_metrics.get("samples", []),
                        step=step,
                        tb_writer=tb_writer,
                        comet_exp=comet_exp,
                    )

                if world_size > 1:
                    is_best_tensor = torch.tensor(int(is_best), device=device, dtype=torch.int32)
                    best_metric_tensor = torch.tensor(best_metric, device=device, dtype=torch.float64)
                    is_best = bool(fabric.broadcast(is_best_tensor, src=0).item())
                    best_metric = float(fabric.broadcast(best_metric_tensor, src=0).item())

                if is_best:
                    save_checkpoint(
                        best_ckpt_path,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        model_cfg=model_cfg,
                        train_cfg=train_cfg,
                        global_step=step,
                        best_val_wer=best_metric,
                        sampler=sampler,
                        fabric=fabric,
                    )

            if step % train_cfg.save_every_steps == 0 or step == total_steps:
                save_checkpoint(
                    last_ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    model_cfg=model_cfg,
                    train_cfg=train_cfg,
                    global_step=step,
                    best_val_wer=best_metric,
                    sampler=sampler,
                    fabric=fabric,
                )
    finally:
        close_loggers(tb_writer=tb_writer, comet_exp=comet_exp)

    return last_ckpt_path


def train_tdt(model_cfg: FastConformerTDTConfig, train_cfg: TrainConfig) -> str:
    """Create Lightning Fabric runtime and execute FastConformer-TDT training."""
    enable_line_buffering()
    fabric = create_fabric(
        device_arg=train_cfg.device,
        use_amp=train_cfg.use_amp,
        amp_dtype=train_cfg.amp_dtype,
        strategy=train_cfg.strategy,
    )
    return launch_fabric(fabric, _run_training, model_cfg, train_cfg)


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train FastConformer-TDT (~48.42M)")
    p.add_argument("--preset", choices=["overfit", "mini", "full"], default="full")

    # Multi-source & streaming data arguments (repeatable, space- or comma-separated)
    p.add_argument(
        "--lhotse_shar_dir",
        action="append",
        nargs="+",
        default=None,
        help="One or more local Lhotse Shar dirs/globs and/or `hf://owner/repo[@rev][/subdir][start:end]` URIs.",
    )
    p.add_argument(
        "--val_lhotse_shar_dir",
        action="append",
        nargs="+",
        default=None,
        help="One or more validation local Lhotse Shar dirs or `hf://` URIs.",
    )
    p.add_argument(
        "--lhotse_cuts_path",
        action="append",
        nargs="+",
        default=None,
        help="One or more Lhotse CutSet JSONL(.gz) manifests.",
    )
    p.add_argument(
        "--val_lhotse_cuts_path",
        action="append",
        nargs="+",
        default=None,
        help="One or more validation Lhotse CutSet JSONL(.gz) manifests.",
    )
    p.add_argument("--lhotse_recordings_path", type=str, default=None)
    p.add_argument("--lhotse_supervisions_path", type=str, default=None)
    p.add_argument(
        "--shard_urls",
        action="append",
        nargs="+",
        default=None,
        help="One or more WebDataset tar shard URLs/globs (streaming fallback).",
    )
    p.add_argument(
        "--val_shard_urls",
        action="append",
        nargs="+",
        default=None,
        help="One or more validation WebDataset tar shard URLs/globs.",
    )
    p.add_argument("--manifest_path", type=str, default=None)
    p.add_argument("--val_manifest_path", type=str, default=None)
    p.add_argument("--balance_alpha", type=float, default=None, help="Temperature balancing exponent across corpora (default: 0.8).")
    p.add_argument(
        "--corpus_weights",
        type=str,
        default=None,
        help="Explicit comma-separated corpus sampling weights matching the order of `--lhotse_shar_dir`.",
    )
    p.add_argument("--max_batch_duration_sec", type=float, default=None)
    p.add_argument("--grad_accum_steps", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--min_duration_sec", type=float, default=None)
    p.add_argument("--max_duration_sec", type=float, default=None)
    p.add_argument("--text_mode", choices=["pnc", "lowercase"], default=None)
    p.add_argument("--numbers_to_words", action=argparse.BooleanOptionalAction, default=None)

    # Model / optimizer / runtime
    p.add_argument("--tokenizer", type=str, default=None)
    p.add_argument("--output_dir", type=str, default="checkpoints/tdt")
    p.add_argument("--resume_from", type=str, default=None, help="Checkpoint path or 'auto' to resume `<output_dir>/last.pt`.")
    p.add_argument("--optimizer", choices=["muonp", "adamw"], default="muonp")
    p.add_argument("--no_muon_decoder", action="store_true")
    p.add_argument("--tdt_chunk_size", type=int, default=4)
    p.add_argument("--total_steps", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--strategy", type=str, default="auto")
    p.add_argument("--amp_dtype", choices=["fp16", "bf16", "fp32", "auto"], default="fp16")

    # Logging & checkpoint cadence
    p.add_argument("--log_every_steps", type=int, default=None)
    p.add_argument("--eval_every_steps", type=int, default=None)
    p.add_argument("--save_every_steps", type=int, default=None)
    p.add_argument("--val_max_samples", type=int, default=None)
    p.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--comet", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--comet_project", type=str, default=None)
    p.add_argument("--comet_workspace", type=str, default=None)
    p.add_argument("--comet_experiment_key", type=str, default=None)
    return p.parse_args(argv)


def _apply_cli_overrides(train_cfg: TrainConfig, args: argparse.Namespace) -> TrainConfig:
    """Apply parsed CLI arguments onto a `TrainConfig` without clobbering unset preset defaults."""
    for field_name in (
        "lhotse_shar_dir",
        "val_lhotse_shar_dir",
        "lhotse_cuts_path",
        "val_lhotse_cuts_path",
        "shard_urls",
        "val_shard_urls",
    ):
        joined = _join_multi_specs(getattr(args, field_name))
        if joined is not None:
            setattr(train_cfg, field_name, joined)

    direct_map = {
        "lhotse_recordings_path": "lhotse_recordings_path",
        "lhotse_supervisions_path": "lhotse_supervisions_path",
        "manifest_path": "manifest_path",
        "val_manifest_path": "val_manifest_path",
        "balance_alpha": "balance_alpha",
        "corpus_weights": "corpus_weights",
        "max_batch_duration_sec": "max_batch_duration_sec",
        "grad_accum_steps": "grad_accum_steps",
        "num_workers": "num_workers",
        "min_duration_sec": "min_duration_sec",
        "max_duration_sec": "max_duration_sec",
        "text_mode": "text_mode",
        "numbers_to_words": "numbers_to_words",
        "tokenizer": "tokenizer_path",
        "output_dir": "output_dir",
        "resume_from": "resume_from",
        "optimizer": "optimizer_type",
        "tdt_chunk_size": "tdt_chunk_size",
        "total_steps": "total_steps",
        "device": "device",
        "strategy": "strategy",
        "amp_dtype": "amp_dtype",
        "log_every_steps": "log_every_steps",
        "eval_every_steps": "eval_every_steps",
        "save_every_steps": "save_every_steps",
        "val_max_samples": "val_max_samples",
        "tensorboard": "tensorboard_enabled",
        "comet": "comet_enabled",
        "comet_project": "comet_project_name",
        "comet_workspace": "comet_workspace",
        "comet_experiment_key": "comet_experiment_key",
    }
    for arg_name, cfg_name in direct_map.items():
        val = getattr(args, arg_name)
        if val is not None:
            setattr(train_cfg, cfg_name, val)

    train_cfg.muon_decoder = not args.no_muon_decoder
    return train_cfg


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _parse_args(argv)
    model_cfg = FastConformerTDTConfig.fastconformer_tdt_48m()
    if args.preset == "overfit":
        model_cfg = FastConformerTDTConfig.fastconformer_tdt_48m(
            block_dropout=0.0, ffn_hidden_dropout=0.0, output_dropout=0.0
        )
        train_cfg = TrainConfig.overfit()
    elif args.preset == "mini":
        train_cfg = TrainConfig.mini_50h()
    else:
        train_cfg = TrainConfig.full()

    _apply_cli_overrides(train_cfg, args)
    train_tdt(model_cfg, train_cfg)


if __name__ == "__main__":
    main()
