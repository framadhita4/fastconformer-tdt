"""Lightning Fabric DDP training entrypoint for FastConformer-TDT (~48.42M, fp16)."""

import argparse
import contextlib
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from fastconformer_tdt.augmentation.lhotse_aug import build_lhotse_cut_transforms
from fastconformer_tdt.config import FastConformerTDTConfig, TrainConfig
from fastconformer_tdt.data.collate import collate_tdt_batch
from fastconformer_tdt.data.datasets import ManifestDataset
from fastconformer_tdt.data.lhotse import build_lhotse_dataloader, has_lhotse_source
from fastconformer_tdt.data.samplers import BalancedDurationBatchSampler
from fastconformer_tdt.data.streaming import WebDatasetTarStreamDataset
from fastconformer_tdt.models.tdt import FastConformerTDT
from fastconformer_tdt.models.tdt_loss import tdt_loss_fp32
from fastconformer_tdt.preprocessing.audio import load_audio_bank
from fastconformer_tdt.preprocessing.text import IndonesianBPETokenizer
from fastconformer_tdt.training.checkpoint import (
    load_checkpoint,
    load_model_weights,
    prune_old_checkpoints,
    save_checkpoint,
)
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


def _summarize_optimizer_groups(optimizer: Any) -> str:
    """Format compact parameter-group breakdown (MuonP vs AdamW) for startup logging."""
    parts: List[str] = []
    for idx, pg in enumerate(optimizer.param_groups):
        n_params = sum(p.numel() for p in pg["params"])
        kind = "muon" if pg.get("use_muon", False) else ("adamw_wd" if pg.get("weight_decay", 0.0) > 0 else "adamw_nowd")
        name = pg.get("name") or f"{kind}#{idx}"
        parts.append(f"{name}={n_params/1e6:.2f}M (lr={pg['lr']:.2e})")
    return ", ".join(parts)


def _extract_group_lrs(optimizer: Any) -> Dict[str, float]:
    """Return representative learning rates per optimizer family for logging."""
    lrs: Dict[str, float] = {}
    for pg in optimizer.param_groups:
        lr = float(pg["lr"])
        if "lr" not in lrs:
            lrs["lr"] = lr
        if pg.get("use_muon", False):
            lrs.setdefault("lr_muon", lr)
        else:
            lrs.setdefault("lr_adamw", lr)
    return lrs


def _log_startup_summary(
    model: FastConformerTDT,
    optimizer: Any,
    model_cfg: FastConformerTDTConfig,
    train_cfg: TrainConfig,
    tokenizer: Optional[IndonesianBPETokenizer],
    precision_label: str,
    world_size: int,
    total_steps: int,
    val_batches: Sequence[Dict[str, Any]],
) -> int:
    """Print detailed model, data, optimizer, schedule, and checkpoint configuration summary."""
    enc_params = sum(p.numel() for p in model.encoder.parameters())
    emb_params = sum(p.numel() for p in model.decoder.token_embedding.parameters())
    dec_params = sum(p.numel() for p in model.decoder.parameters()) - emb_params
    joint_params = sum(p.numel() for p in model.joint.parameters())
    total_params = sum(p.numel() for p in model.parameters())

    log(
        f"[TDT] Model initialized: {total_params:,} params ({total_params/1e6:.2f}M) | "
        f"enc={enc_params/1e6:.2f}M, emb={emb_params/1e6:.2f}M, "
        f"pred={dec_params/1e6:.2f}M, joint={joint_params/1e6:.2f}M"
    )
    log(
        f"[TDT] Runtime: mode={train_cfg.mode} | precision={precision_label} | "
        f"strategy={train_cfg.strategy} | world_size={world_size} | seed={train_cfg.seed}"
    )
    log(
        f"[TDT] Optimizer: {train_cfg.optimizer_type} (muon_decoder={train_cfg.muon_decoder}) | "
        f"groups=[{_summarize_optimizer_groups(optimizer)}]"
    )
    log(
        f"[TDT] Schedule: total_steps={total_steps} | warmup={train_cfg.warmup_steps} ({train_cfg.warmup_strategy}) | "
        f"anneal={max(1, total_steps - train_cfg.warmup_steps)} ({train_cfg.anneal_strategy}) | "
        f"lr={train_cfg.initial_lr:.2e}->{train_cfg.max_lr:.2e}->{train_cfg.final_lr:.2e} | "
        f"grad_clip={train_cfg.grad_clip_norm} | grad_accum={train_cfg.grad_accum_steps}"
    )
    log(
        f"[TDT] Batch/TDT: max_batch_dur={train_cfg.max_batch_duration_sec}s | "
        f"dur=[{train_cfg.min_duration_sec}, {train_cfg.max_duration_sec}]s | "
        f"num_workers={train_cfg.num_workers} | pin_memory={train_cfg.pin_memory} | "
        f"lhotse_buckets={train_cfg.lhotse_num_buckets} | lhotse_buffer={train_cfg.lhotse_buffer_size} | "
        f"shuffle_shards={train_cfg.lhotse_shuffle_shards} | "
        f"tdt_chunk_size={train_cfg.tdt_chunk_size} | tdt_reduction={train_cfg.tdt_reduction}"
    )
    log(
        f"[TDT] Text/Aug: text_mode={train_cfg.text_mode!r} | numbers_to_words={train_cfg.numbers_to_words} | "
        f"spec_aug={train_cfg.spec_augment_enabled} (warmup={train_cfg.spec_augment_warmup_steps}) | "
        f"noise_prob={train_cfg.noise_prob} (snr={train_cfg.snr_db_range}, musan={bool(train_cfg.musan_cuts_path)}) | "
        f"rir_prob={train_cfg.rir_prob} (manifest={bool(train_cfg.rir_recordings_path)}) | "
        f"speed_prob={train_cfg.speed_perturb_prob} | lowpass_prob={train_cfg.lowpass_prob} | "
        f"vol_prob={train_cfg.volume_perturb_prob}"
    )
    if tokenizer is not None:
        log(
            f"[TDT] Tokenizer: {tokenizer.model_path} "
            f"(vocab_size={tokenizer.vocab_size}, blank_id={tokenizer.blank_id})"
        )
    else:
        log(f"[TDT] Tokenizer: None (vocab_size={model_cfg.vocab_size}, synthetic/precomputed mode)")

    if train_cfg.lhotse_shar_dir:
        log(
            f"[TDT] Train source (Lhotse Shar): {train_cfg.lhotse_shar_dir} | "
            f"balance_alpha={train_cfg.balance_alpha} | corpus_weights={train_cfg.corpus_weights}"
        )
    elif train_cfg.shard_urls:
        log(f"[TDT] Train source (WebDataset tar stream): {train_cfg.shard_urls}")
    elif train_cfg.lhotse_cuts_path:
        log(f"[TDT] Train source (Lhotse CutSet): {train_cfg.lhotse_cuts_path}")
    elif train_cfg.manifest_path:
        log(f"[TDT] Train source (Manifest): {train_cfg.manifest_path}")
    else:
        raise ValueError(
            "No training data source configured. Provide one of: "
            "`lhotse_shar_dir`, `lhotse_cuts_path`, `lhotse_recordings_path`, "
            "`shard_urls`, or `manifest_path`."
        )

    val_utts = sum(int(b["waveforms"].shape[0]) for b in val_batches)
    log(f"[TDT] Validation set: {len(val_batches)} batch(es), {val_utts} utterance(s)")
    log(
        f"[TDT] Cadence: output_dir={train_cfg.output_dir} | log_every={train_cfg.log_every_steps} | "
        f"eval_every={train_cfg.eval_every_steps} | save_every={train_cfg.save_every_steps} | "
        f"max_checkpoints={train_cfg.max_checkpoints} | resume_from={train_cfg.resume_from}"
    )
    return total_params


def _resolve_resume_data_seed(
    *,
    base_seed: int,
    start_step: int,
    resume_count: int,
    has_sampler_state: bool,
    mode: str,
) -> int:
    """Return the shared (rank-invariant) data-loading seed, rotating on resume without sampler state."""
    if mode == "overfit" or start_step <= 0 or has_sampler_state:
        return int(base_seed)
    return int(base_seed) + int(start_step) + int(resume_count)


def _build_train_loader(
    model_cfg: FastConformerTDTConfig,
    train_cfg: TrainConfig,
    tokenizer: Optional[IndonesianBPETokenizer],
    rank: int,
    world_size: int,
    seed_override: Optional[int] = None,
) -> Tuple[DataLoader, Optional[Any]]:
    effective_seed = int(train_cfg.seed if seed_override is None else seed_override)
    noise_bank = (
        load_audio_bank(train_cfg.noise_bank_path, target_sr=model_cfg.sample_rate)
        if train_cfg.noise_bank_path
        else []
    )
    if has_lhotse_source(train_cfg, val=False):
        use_lhotse_cutmix = bool(train_cfg.musan_cuts_path) and train_cfg.noise_prob > 0.0
        cut_transforms = None
        if train_cfg.mode != "overfit" and (
            use_lhotse_cutmix
            or train_cfg.rir_prob > 0.0
            or train_cfg.speed_perturb_prob > 0.0
            or train_cfg.lowpass_prob > 0.0
            or train_cfg.volume_perturb_prob > 0.0
        ):
            cut_transforms = build_lhotse_cut_transforms(
                sample_rate=model_cfg.sample_rate,
                noise_cuts_path=train_cfg.musan_cuts_path,
                noise_prob=train_cfg.noise_prob if use_lhotse_cutmix else 0.0,
                snr_db_range=train_cfg.snr_db_range,
                rir_recordings_path=train_cfg.rir_recordings_path,
                rir_prob=train_cfg.rir_prob,
                rir_early_only=train_cfg.rir_early_only,
                speed_perturb_prob=train_cfg.speed_perturb_prob,
                speed_perturb_factors=train_cfg.speed_perturb_factors,
                lowpass_prob=train_cfg.lowpass_prob,
                lowpass_freq_range=train_cfg.lowpass_freq_range,
                volume_perturb_prob=train_cfg.volume_perturb_prob,
                volume_scale_range=train_cfg.volume_scale_range,
                aug_stream_buffer_size=train_cfg.aug_stream_buffer_size,
                aug_stream_refresh_every=train_cfg.aug_stream_refresh_every,
                seed="randomized",
            )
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
            noise_prob=0.0 if use_lhotse_cutmix else train_cfg.noise_prob,
            noise_snr_range=train_cfg.snr_db_range,
            noise_bank=noise_bank,
            num_buckets=train_cfg.lhotse_num_buckets,
            buffer_size=train_cfg.lhotse_buffer_size,
            shuffle=(train_cfg.mode != "overfit"),
            shuffle_shards=train_cfg.lhotse_shuffle_shards,
            num_workers=train_cfg.num_workers,
            pin_memory=(train_cfg.pin_memory and torch.cuda.is_available()),
            rank=rank,
            world_size=world_size,
            seed=effective_seed,
            text_mode=train_cfg.text_mode,
            numbers_to_words=train_cfg.numbers_to_words,
            balance_alpha=train_cfg.balance_alpha,
            corpus_weights=train_cfg.corpus_weights,
            cut_transforms=cut_transforms,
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
            seed=effective_seed,
            infinite=True,
        )
        return (
            DataLoader(
                ds,
                batch_size=None,
                num_workers=train_cfg.num_workers,
                pin_memory=(train_cfg.pin_memory and torch.cuda.is_available()),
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
            seed=effective_seed,
            rank=rank,
            world_size=world_size,
        )
        return (
            DataLoader(
                ds,
                batch_sampler=sampler,
                collate_fn=collate_tdt_batch,
                num_workers=train_cfg.num_workers,
                pin_memory=(train_cfg.pin_memory and torch.cuda.is_available()),
            ),
            sampler,
        )

    raise ValueError(
        "No training data source configured. Provide one of: "
        "`lhotse_shar_dir`, `lhotse_cuts_path`, `lhotse_recordings_path`, "
        "`shard_urls`, or `manifest_path`."
    )


def _forward_backward_tdt_chunked(
    *,
    fabric: Any,
    model: nn.Module,
    feats: torch.Tensor,
    feat_lens: torch.Tensor,
    targets: torch.Tensor,
    tgt_lens: torch.Tensor,
    tdt_chunk_size: Optional[int],
    reduction: str,
    grad_accum: int,
    is_no_sync: bool,
) -> float:
    """Run forward + backward under Fabric autocast with true 1-pass chunked TDT backward.

    When `batch_size > tdt_chunk_size`, each chunk runs `joint + tdt_loss_fp32` and calls
    `backward()` immediately before moving to the next chunk, freeing `(cB, cT, cU+1, V)` logits
    while accumulating identical gradients into `enc_out`/`pred_out` and `joint` parameters
    (zero recomputation).
    """
    raw_model = unwrap_module(model)
    precision = getattr(getattr(fabric, "strategy", None), "precision", None)
    scaler = getattr(precision, "scaler", None)

    def _make_fwd_ctx():
        if precision is not None and hasattr(precision, "forward_context"):
            return precision.forward_context()
        return contextlib.nullcontext()

    batch_size = int(feats.shape[0])
    use_chunked = (
        tdt_chunk_size is not None
        and tdt_chunk_size > 0
        and batch_size > tdt_chunk_size
        and reduction in ("mean", "sum")
    )

    if not use_chunked:
        with fabric.no_backward_sync(model, enabled=is_no_sync):
            with _make_fwd_ctx():
                out = raw_model.compute_loss(
                    feats,
                    feat_lens,
                    targets,
                    tgt_lens,
                    tdt_chunk_size=tdt_chunk_size,
                    reduction=reduction,
                )
            loss = out["loss"] / float(grad_accum)
            fabric.backward(loss)
            return float(loss.detach().item())

    # 1. Encode and run prediction network once under Fabric autocast.
    with _make_fwd_ctx():
        enc_out, enc_lens = raw_model.encode(feats, feat_lens)
        bos = torch.full(
            (batch_size, 1), raw_model.cfg.blank_id, device=targets.device, dtype=targets.dtype
        )
        decoder_in = torch.cat([bos, targets], dim=1)
        pred_out = raw_model.decoder(decoder_in, lengths=tgt_lens + 1)

    if reduction == "mean":
        valid_count = max(1, int((enc_lens > 0).sum().item()))
        loss_divisor = float(valid_count * grad_accum)
    else:
        loss_divisor = float(grad_accum)

    enc_grad = torch.zeros_like(enc_out) if enc_out.requires_grad else None
    pred_grad = torch.zeros_like(pred_out) if pred_out.requires_grad else None
    total_loss_val = 0.0

    chunk_starts = list(range(0, batch_size, int(tdt_chunk_size)))
    last_chunk_idx = len(chunk_starts) - 1

    # 2. Run joint + TDT loss + backward per chunk so logits are freed before the next chunk.
    for chunk_idx, start in enumerate(chunk_starts):
        end = min(batch_size, start + int(tdt_chunk_size))
        is_last_chunk = chunk_idx == last_chunk_idx

        c_enc_lens = enc_lens[start:end]
        c_tgt_lens = tgt_lens[start:end]
        c_max_t = max(1, int(c_enc_lens.max().item())) if c_enc_lens.numel() > 0 else 1
        c_max_t = min(c_max_t, enc_out.shape[1])
        c_max_u = int(c_tgt_lens.max().item()) if c_tgt_lens.numel() > 0 else 0
        c_max_u = min(c_max_u, targets.shape[1])

        c_enc = enc_out[start:end, :c_max_t, :].detach().requires_grad_(enc_out.requires_grad)
        c_pred = pred_out[start:end, : c_max_u + 1, :].detach().requires_grad_(pred_out.requires_grad)
        c_tgt = targets[start:end, :c_max_u]

        chunk_no_sync = is_no_sync or (not is_last_chunk)
        with fabric.no_backward_sync(model, enabled=chunk_no_sync):
            with _make_fwd_ctx():
                c_tok, c_dur = raw_model.joint(c_enc, c_pred)
                c_loss_sum = tdt_loss_fp32(
                    token_logits=c_tok,
                    duration_logits=c_dur,
                    targets=c_tgt,
                    enc_lengths=c_enc_lens,
                    target_lengths=c_tgt_lens,
                    durations=raw_model.cfg.durations,
                    blank_id=raw_model.cfg.blank_id,
                    fastemit_lambda=raw_model.cfg.fastemit_lambda,
                    reduction="sum",
                )
            c_loss_scaled = c_loss_sum / loss_divisor
            total_loss_val += float(c_loss_scaled.detach().item())

            if scaler is not None:
                scaler.scale(c_loss_scaled).backward()
            else:
                c_loss_scaled.backward()

        if enc_grad is not None and c_enc.grad is not None:
            enc_grad[start:end, :c_max_t, :] += c_enc.grad
        if pred_grad is not None and c_pred.grad is not None:
            pred_grad[start:end, : c_max_u + 1, :] += c_pred.grad

        del c_tok, c_dur, c_loss_sum, c_loss_scaled, c_enc, c_pred

    # 3. Backprop accumulated (and already GradScaler-scaled) grads through encoder/decoder once.
    out_tensors: List[torch.Tensor] = []
    grad_tensors: List[torch.Tensor] = []
    if enc_grad is not None:
        out_tensors.append(enc_out)
        grad_tensors.append(enc_grad)
    if pred_grad is not None:
        out_tensors.append(pred_out)
        grad_tensors.append(pred_grad)
    if out_tensors:
        with fabric.no_backward_sync(model, enabled=is_no_sync):
            torch.autograd.backward(out_tensors, grad_tensors)

    return total_loss_val


def _run_training(
    fabric: Any,
    model_cfg: FastConformerTDTConfig,
    train_cfg: TrainConfig,
) -> str:
    is_main = fabric.is_global_zero
    device = fabric.device
    rank = int(fabric.global_rank)
    world_size = int(fabric.world_size)
    if not (has_lhotse_source(train_cfg, val=False) or train_cfg.shard_urls or train_cfg.manifest_path):
        raise ValueError(
            "No training data source configured. Provide one of: "
            "`lhotse_shar_dir`, `lhotse_cuts_path`, `lhotse_recordings_path`, "
            "`shard_urls`, or `manifest_path`."
        )
    if not (has_lhotse_source(train_cfg, val=True) or train_cfg.val_manifest_path):
        raise ValueError(
            "No validation data source configured. Provide one of: "
            "`val_lhotse_shar_dir`, `val_lhotse_cuts_path`, or `val_manifest_path`."
        )
    if is_main:
        os.makedirs(train_cfg.output_dir, exist_ok=True)
    fabric.barrier()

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

    start_step = 0
    epoch = 0
    best_metric = float("inf")
    resume_count = 0
    cumulative_audio_sec = 0.0
    epoch_audio_sec = 0.0
    epoch_batches = 0
    sampler_state: Optional[Dict[str, Any]] = None
    comet_restored = False
    resumed_from_path: Optional[str] = None
    initialized_from_path: Optional[str] = None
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
        try:
            ckpt = load_checkpoint(fabric, resume_path, state=state, strict=True)
        except KeyError as exc:
            if "optimizer_state_dict" not in str(exc):
                raise
            if train_cfg.mode != "finetune":
                raise KeyError(
                    f"Checkpoint {resume_path!r} does not contain 'optimizer_state_dict' (weights-only checkpoint). "
                    f"Use `init_from={resume_path}` (or `--init_from {resume_path}`) to initialize weights "
                    f"without resuming optimizer/scheduler state."
                ) from exc
            load_model_weights(fabric, resume_path, model, strict=True)
            initialized_from_path = resume_path
            if is_main:
                log(
                    f"[Checkpoint] Weights-only checkpoint detected ({resume_path}); "
                    f"loaded model weights and starting fresh at step 0 with new optimizer/scheduler/Comet."
                )
        else:
            resumed_from_path = resume_path
            start_step = int(ckpt.get("global_step", ckpt.get("step", 0)))
            epoch = int(ckpt.get("epoch", 0))
            best_metric = float(ckpt.get("best_val_wer", best_metric))
            resume_count = int(ckpt.get("resume_count", 0)) + 1
            cumulative_audio_sec = float(ckpt.get("cumulative_audio_sec", 0.0))
            epoch_audio_sec = float(ckpt.get("epoch_audio_sec", 0.0))
            epoch_batches = int(ckpt.get("epoch_batches", 0))
            sampler_state = ckpt.get("sampler_state_dict")

            prev_train_cfg = ckpt.get("train_config")
            if (
                not train_cfg.comet_experiment_key
                and prev_train_cfg is not None
                and getattr(prev_train_cfg, "comet_experiment_key", None)
            ):
                train_cfg.comet_experiment_key = prev_train_cfg.comet_experiment_key
                comet_restored = True
    elif is_main and train_cfg.resume_from and not train_cfg.init_from:
        log(f"[Checkpoint] No existing checkpoint found for resume_from={train_cfg.resume_from!r}; starting fresh.")

    if resumed_from_path is None and initialized_from_path is None and train_cfg.init_from:
        if not os.path.isfile(train_cfg.init_from):
            raise FileNotFoundError(f"init_from checkpoint not found: {train_cfg.init_from}")
        load_model_weights(fabric, train_cfg.init_from, model, strict=True)
        initialized_from_path = train_cfg.init_from
        if is_main:
            log(
                f"[Checkpoint] Initialized model weights from {train_cfg.init_from} "
                f"(starting fresh at step 0 with new optimizer/scheduler)."
            )

    last_ckpt_path = os.path.join(train_cfg.output_dir, "last.pt")
    best_ckpt_path = os.path.join(train_cfg.output_dir, "best.pt")
    if start_step >= total_steps:
        if is_main:
            log(f"[TDT] Checkpoint already at step {start_step} >= total_steps {total_steps}; nothing to do.")
        return last_ckpt_path

    data_seed = _resolve_resume_data_seed(
        base_seed=train_cfg.seed,
        start_step=start_step,
        resume_count=resume_count,
        has_sampler_state=(sampler_state is not None),
        mode=train_cfg.mode,
    )
    train_loader, sampler = _build_train_loader(
        model_cfg,
        train_cfg,
        tokenizer,
        rank,
        world_size,
        seed_override=data_seed,
    )
    train_loader = fabric.setup_dataloaders(train_loader, use_distributed_sampler=False)
    val_batches = build_val_batches(model_cfg, train_cfg, tokenizer=tokenizer) if is_main else []

    total_params = sum(p.numel() for p in model.parameters())
    if is_main:
        precision_label = str(
            getattr(getattr(fabric.strategy, "precision", None), "precision", train_cfg.amp_dtype)
        )
        total_params = _log_startup_summary(
            model=unwrap_module(model),
            optimizer=optimizer,
            model_cfg=model_cfg,
            train_cfg=train_cfg,
            tokenizer=tokenizer,
            precision_label=precision_label,
            world_size=world_size,
            total_steps=total_steps,
            val_batches=val_batches,
        )

    if resumed_from_path is not None:
        sampler_restored = False
        if sampler_state is not None and sampler is not None and hasattr(sampler, "load_state_dict"):
            try:
                sampler.load_state_dict(sampler_state)
                sampler_restored = True
            except Exception as exc:
                if is_main:
                    log(f"[Checkpoint WARNING] Could not restore sampler state ({exc}); continuing from step {start_step}.")
        if is_main:
            remaining = max(0, total_steps - start_step)
            seed_note = (
                f"data_seed={data_seed} (rotated from base_seed={train_cfg.seed}, resume#{resume_count})"
                if data_seed != int(train_cfg.seed)
                else f"data_seed={data_seed}"
            )
            log(
                f"[Checkpoint] Resumed from {resumed_from_path} | step={start_step}/{total_steps} "
                f"(remaining={remaining}) | epoch={epoch} | best_val_wer={best_metric:.4f} | "
                f"sampler_restored={sampler_restored} | {seed_note} | "
                f"seen_h={cumulative_audio_sec/3600.0:.1f}h | comet_restored={comet_restored}"
            )

    tb_writer, comet_exp = init_loggers(train_cfg, model_cfg, is_main=is_main, stage_tag="TDT")
    if comet_exp is not None and hasattr(comet_exp, "log_parameter"):
        comet_exp.log_parameter("model/total_params", total_params)
    jsonl_path = os.path.join(train_cfg.output_dir, "metrics.jsonl")

    spec_aug_active = True
    if spec_aug is not None and train_cfg.spec_augment_warmup_steps > 0:
        spec_aug_active = start_step >= train_cfg.spec_augment_warmup_steps
        spec_aug.set_enabled(spec_aug_active)
        if is_main and not spec_aug_active:
            log(f"[TDT] SpecAugment paused until step {train_cfg.spec_augment_warmup_steps}")

    fixed_batch: Optional[Dict[str, Any]] = None
    data_iter: Optional[Any] = None
    if train_cfg.mode == "overfit":
        fixed_batch = next(iter(train_loader))
    else:
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        data_iter = iter(train_loader)

    grad_accum = max(1, int(train_cfg.grad_accum_steps))
    model.train()
    frontend.train()
    t0 = time.monotonic()
    interval_t0 = t0
    interval_steps = 0
    interval_audio_sec = 0.0
    interval_utts = 0
    interval_data_wait_sec = 0.0

    step = start_step
    try:
        while step < total_steps:
            if spec_aug is not None and train_cfg.spec_augment_warmup_steps > 0:
                should_enable = step >= train_cfg.spec_augment_warmup_steps
                if should_enable != spec_aug_active:
                    spec_aug_active = should_enable
                    spec_aug.set_enabled(spec_aug_active)
                    if is_main:
                        log(f"[TDT] SpecAugment {'enabled' if spec_aug_active else 'disabled'} at step {step}")

            optimizer.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            step_audio_sec = 0.0
            step_utts = 0

            for accum_idx in range(grad_accum):
                if fixed_batch is not None:
                    batch = fixed_batch
                else:
                    assert data_iter is not None
                    wait_t0 = time.monotonic()
                    try:
                        batch = next(data_iter)
                    except StopIteration:
                        epoch += 1
                        epoch_audio_sec = 0.0
                        epoch_batches = 0
                        if sampler is not None and hasattr(sampler, "set_epoch"):
                            sampler.set_epoch(epoch)
                        if is_main:
                            log(f"[TDT] Data iterator exhausted; starting epoch {epoch} at step {step}")
                        data_iter = iter(train_loader)
                        batch = next(data_iter)
                    interval_data_wait_sec += time.monotonic() - wait_t0

                wavs = batch["waveforms"].to(device, non_blocking=True)
                wav_lens = batch["waveform_lengths"].to(device, non_blocking=True)
                targets = batch["targets"].to(device, non_blocking=True)
                tgt_lens = batch["target_lengths"].to(device, non_blocking=True)
                batch_audio_sec = float(wav_lens.sum().item()) / float(model_cfg.sample_rate)
                step_audio_sec += batch_audio_sec
                epoch_audio_sec += batch_audio_sec
                cumulative_audio_sec += batch_audio_sec
                epoch_batches += 1
                step_utts += int(wavs.shape[0])

                is_no_sync = accum_idx < grad_accum - 1
                feats, feat_lens = frontend(wavs, wav_lens)
                step_loss_val += _forward_backward_tdt_chunked(
                    fabric=fabric,
                    model=model,
                    feats=feats,
                    feat_lens=feat_lens,
                    targets=targets,
                    tgt_lens=tgt_lens,
                    tdt_chunk_size=train_cfg.tdt_chunk_size,
                    reduction=train_cfg.tdt_reduction,
                    grad_accum=grad_accum,
                    is_no_sync=is_no_sync,
                )

            precision_plugin = getattr(getattr(fabric, "strategy", None), "precision", None)
            scaler = getattr(precision_plugin, "scaler", None)
            grad_norm_val: Optional[float] = None
            nonfinite_grad = False
            if train_cfg.grad_clip_norm and train_cfg.grad_clip_norm > 0.0:
                gn = fabric.clip_gradients(
                    model,
                    optimizer,
                    max_norm=train_cfg.grad_clip_norm,
                    error_if_nonfinite=(scaler is None),
                )
                if gn is not None:
                    grad_norm_val = float(gn.item()) if torch.is_tensor(gn) else float(gn)
                    if not (grad_norm_val == grad_norm_val and abs(grad_norm_val) != float("inf")):
                        nonfinite_grad = True
                        if is_main:
                            cur_scale = (
                                float(scaler.get_scale())
                                if (scaler is not None and hasattr(scaler, "get_scale"))
                                else float("nan")
                            )
                            log(
                                f"[TDT] Non-finite grad norm at step {step + 1} "
                                f"(grad_scale={cur_scale:.1f}); GradScaler will skip update and back off."
                            )

            optimizer.step()
            if not nonfinite_grad:
                scheduler.step()
            step += 1
            interval_steps += 1
            interval_audio_sec += step_audio_sec
            interval_utts += step_utts

            if is_main and (step % train_cfg.log_every_steps == 0 or step == 1 or step == total_steps):
                now = time.monotonic()
                elapsed = max(1e-6, now - t0)
                dt = max(1e-6, now - interval_t0)
                steps_per_sec = interval_steps / dt
                audio_sec_per_step = interval_audio_sec / float(max(1, interval_steps))
                audio_sec_per_sec = interval_audio_sec / dt
                utts_per_sec = interval_utts / dt
                steps_done = max(1, step - start_step)
                eta = (total_steps - step) * (elapsed / steps_done)
                group_lrs = _extract_group_lrs(optimizer)
                lr_parts = []
                if "lr_muon" in group_lrs:
                    lr_parts.append(f"lr_m={group_lrs['lr_muon']:.2e}")
                if "lr_adamw" in group_lrs:
                    lr_parts.append(f"lr_a={group_lrs['lr_adamw']:.2e}")
                lr_str = " ".join(lr_parts) if lr_parts else f"lr={group_lrs['lr']:.2e}"
                gn_str = f" gnorm={grad_norm_val:.2f}" if grad_norm_val is not None else ""
                mem_str = ""
                peak_vram_gb: Optional[float] = None
                if device.type == "cuda" and torch.cuda.is_available():
                    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
                    mem_str = f" vram={peak_vram_gb:.2f}G"
                wait_per_step_sec = interval_data_wait_sec / float(max(1, interval_steps))
                wait_pct = 100.0 * min(1.0, interval_data_wait_sec / dt)
                log(
                    f"[step {step:>6d}/{total_steps}] ep={epoch} tdt_loss={step_loss_val:.4f}"
                    f"{gn_str} {lr_str} {steps_per_sec:.2f} step/s "
                    f"({utts_per_sec:.1f} utt/s, {audio_sec_per_sec:.1f} audio_s/s, "
                    f"seen={cumulative_audio_sec/3600.0:.1f}h) "
                    f"wait={wait_per_step_sec*1000.0:.0f}ms ({wait_pct:.0f}%){mem_str} "
                    f"elapsed={format_duration(elapsed)} eta={format_duration(eta)}"
                )
                scalar_train: Dict[str, float] = {
                    "train/tdt_loss": step_loss_val,
                    "train/epoch": float(epoch),
                    "train/lr": group_lrs["lr"],
                    "train/steps_per_sec": steps_per_sec,
                    "train/utts_per_sec": utts_per_sec,
                    "train/audio_sec_per_step": audio_sec_per_step,
                    "train/audio_sec_per_sec": audio_sec_per_sec,
                    "train/audio_hours": cumulative_audio_sec / 3600.0,
                    "train/epoch_audio_hours": epoch_audio_sec / 3600.0,
                    "train/data_seed": float(data_seed),
                    "train/data_wait_sec": wait_per_step_sec,
                    "train/data_wait_pct": wait_pct,
                }
                if "lr_muon" in group_lrs:
                    scalar_train["train/lr_muon"] = group_lrs["lr_muon"]
                if "lr_adamw" in group_lrs:
                    scalar_train["train/lr_adamw"] = group_lrs["lr_adamw"]
                if grad_norm_val is not None:
                    scalar_train["train/grad_norm"] = grad_norm_val
                if peak_vram_gb is not None:
                    scalar_train["train/peak_vram_gb"] = peak_vram_gb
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
                interval_utts = 0
                interval_data_wait_sec = 0.0

            ckpt_extra_state = {
                "resume_count": resume_count,
                "data_seed": data_seed,
                "cumulative_audio_sec": cumulative_audio_sec,
                "epoch_audio_sec": epoch_audio_sec,
                "epoch_batches": epoch_batches,
            }

            if step % train_cfg.eval_every_steps == 0 or step == total_steps:
                is_best = False
                if is_main and val_batches:
                    eval_t0 = time.monotonic()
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
                    eval_sec = time.monotonic() - eval_t0
                    dur_str = " ".join(f"d{k}:{v:.2f}" for k, v in val_metrics["duration_hist"].items())
                    if val_metrics["pnc_wer"] < best_metric:
                        best_metric = float(val_metrics["pnc_wer"])
                        is_best = True
                    best_tag = " [NEW BEST]" if is_best else ""
                    log(
                        f"  [VAL step {step}] loss={val_metrics['tdt_loss']:.4f} "
                        f"pnc_wer={val_metrics['pnc_wer']:.4f} norm_wer={val_metrics['norm_wer']:.4f} "
                        f"pnc_cer={val_metrics['pnc_cer']:.4f} norm_cer={val_metrics['norm_cer']:.4f} "
                        f"blank={val_metrics['blank_ratio']:.3f} mean_d={val_metrics['mean_duration']:.2f} "
                        f"[{dur_str}] ({eval_sec:.1f}s){best_tag}"
                    )
                    scalar_log = {
                        "val/tdt_loss": val_metrics["tdt_loss"],
                        "val/pnc_wer": val_metrics["pnc_wer"],
                        "val/best_pnc_wer": best_metric,
                        "val/norm_wer": val_metrics["norm_wer"],
                        "val/pnc_cer": val_metrics["pnc_cer"],
                        "val/norm_cer": val_metrics["norm_cer"],
                        "val/blank_ratio": val_metrics["blank_ratio"],
                        "val/mean_duration": val_metrics["mean_duration"],
                        "val/eval_sec": eval_sec,
                    }
                    for k, v in val_metrics["duration_hist"].items():
                        scalar_log[f"val/dur_frac_{k}"] = v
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
                        epoch=epoch,
                        sampler=sampler,
                        fabric=fabric,
                        extra_state=ckpt_extra_state,
                    )
                    if is_main:
                        log(f"[Checkpoint] Saved best checkpoint: {best_ckpt_path} (val/pnc_wer={best_metric:.4f})")

            if step % train_cfg.save_every_steps == 0 or step == total_steps:
                if train_cfg.max_checkpoints > 0:
                    step_ckpt_path = os.path.join(train_cfg.output_dir, f"step_{step:06d}.pt")
                    save_checkpoint(
                        step_ckpt_path,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        model_cfg=model_cfg,
                        train_cfg=train_cfg,
                        global_step=step,
                        best_val_wer=best_metric,
                        epoch=epoch,
                        sampler=sampler,
                        fabric=fabric,
                        extra_state=ckpt_extra_state,
                    )
                    if is_main:
                        log(f"[Checkpoint] Saved step checkpoint: {step_ckpt_path}")
                    prune_old_checkpoints(
                        train_cfg.output_dir,
                        max_checkpoints=train_cfg.max_checkpoints,
                        is_main=is_main,
                    )

                save_checkpoint(
                    last_ckpt_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    model_cfg=model_cfg,
                    train_cfg=train_cfg,
                    global_step=step,
                    best_val_wer=best_metric,
                    epoch=epoch,
                    sampler=sampler,
                    fabric=fabric,
                    extra_state=ckpt_extra_state,
                )
                if is_main:
                    log(f"[Checkpoint] Saved last checkpoint: {last_ckpt_path}")

        if is_main:
            total_elapsed = time.monotonic() - t0
            log(
                f"[TDT] Training complete at step {step}/{total_steps} in {format_duration(total_elapsed)} | "
                f"best_val_wer={best_metric:.4f} | last={last_ckpt_path} | "
                f"best={best_ckpt_path if os.path.isfile(best_ckpt_path) else 'N/A'}"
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
    p.add_argument("--preset", choices=["overfit", "mini", "full", "finetune"], default="full")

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

    # Lhotse-native on-the-fly augmentation arguments
    p.add_argument("--musan_cuts_path", type=str, default=None, help="Comma-separated Lhotse noise CutSet/RecordingSet manifests or Shar dirs/`hf://` URIs for CutMix.")
    p.add_argument("--rir_recordings_path", type=str, default=None, help="Comma-separated Lhotse RIR RecordingSet/CutSet manifests or Shar dirs/`hf://` URIs for ReverbWithImpulseResponse.")
    p.add_argument("--aug_stream_buffer_size", type=int, default=None, help="Fixed rolling buffer size when streaming RIR/noise augmentations from Lhotse Shar.")
    p.add_argument("--aug_stream_refresh_every", type=int, default=None, help="Replace 1 item in the streaming aug rolling buffer every N draws.")
    p.add_argument("--noise_prob", type=float, default=None)
    p.add_argument("--snr_min", type=float, default=None)
    p.add_argument("--snr_max", type=float, default=None)
    p.add_argument("--rir_prob", type=float, default=None)
    p.add_argument("--rir_early_only", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--speed_perturb_prob", type=float, default=None)
    p.add_argument("--lowpass_prob", type=float, default=None)
    p.add_argument("--volume_perturb_prob", type=float, default=None)

    # Model / optimizer / runtime
    p.add_argument("--tokenizer", type=str, default=None)
    p.add_argument("--output_dir", type=str, default="checkpoints/tdt")
    p.add_argument(
        "--init_from",
        type=str,
        default=None,
        help="Weights-only checkpoint path (e.g., averaged/SWA `.pt`) to initialize model weights without resuming optimizer/step.",
    )
    p.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Checkpoint path, directory, or 'auto'/'latest' to resume `last.pt` (falling back to latest `step_*.pt`).",
    )
    p.add_argument("--optimizer", choices=["muonp", "adamw"], default="muonp")
    p.add_argument("--no_muon_decoder", action="store_true")
    p.add_argument("--tdt_chunk_size", type=int, default=4)
    p.add_argument("--total_steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--strategy", type=str, default="auto")
    p.add_argument("--amp_dtype", choices=["fp16", "bf16", "fp32", "auto"], default="fp16")

    # Logging & checkpoint cadence
    p.add_argument("--log_every_steps", type=int, default=None)
    p.add_argument("--eval_every_steps", type=int, default=None)
    p.add_argument("--save_every_steps", type=int, default=None)
    p.add_argument(
        "--max_checkpoints",
        type=int,
        default=None,
        help="Maximum number of periodic `step_*.pt` checkpoints to keep (0 disables step_*.pt copies).",
    )
    p.add_argument("--val_max_samples", type=int, default=None)
    p.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=True)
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
        "musan_cuts_path": "musan_cuts_path",
        "rir_recordings_path": "rir_recordings_path",
        "aug_stream_buffer_size": "aug_stream_buffer_size",
        "aug_stream_refresh_every": "aug_stream_refresh_every",
        "noise_prob": "noise_prob",
        "rir_prob": "rir_prob",
        "rir_early_only": "rir_early_only",
        "speed_perturb_prob": "speed_perturb_prob",
        "lowpass_prob": "lowpass_prob",
        "volume_perturb_prob": "volume_perturb_prob",
        "tokenizer": "tokenizer_path",
        "output_dir": "output_dir",
        "init_from": "init_from",
        "resume_from": "resume_from",
        "optimizer": "optimizer_type",
        "tdt_chunk_size": "tdt_chunk_size",
        "total_steps": "total_steps",
        "seed": "seed",
        "device": "device",
        "strategy": "strategy",
        "amp_dtype": "amp_dtype",
        "log_every_steps": "log_every_steps",
        "eval_every_steps": "eval_every_steps",
        "save_every_steps": "save_every_steps",
        "max_checkpoints": "max_checkpoints",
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

    if args.snr_min is not None or args.snr_max is not None:
        cur_lo, cur_hi = train_cfg.snr_db_range
        train_cfg.snr_db_range = (
            float(cur_lo if args.snr_min is None else args.snr_min),
            float(cur_hi if args.snr_max is None else args.snr_max),
        )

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
    elif args.preset == "finetune":
        train_cfg = TrainConfig.finetune()
    else:
        train_cfg = TrainConfig.full()

    _apply_cli_overrides(train_cfg, args)
    train_tdt(model_cfg, train_cfg)


if __name__ == "__main__":
    main()
