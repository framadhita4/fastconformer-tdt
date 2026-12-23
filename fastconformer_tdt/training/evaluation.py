"""Validation batch builder and dual-metric (PnC + normalized) TDT evaluation loop."""

from typing import Any, Dict, List, Optional, Sequence

import torch
from torch.utils.data import DataLoader

from fastconformer_tdt.config import FastConformerTDTConfig, TrainConfig
from fastconformer_tdt.data.collate import collate_tdt_batch
from fastconformer_tdt.data.datasets import ManifestDataset, SyntheticSmokeDataset
from fastconformer_tdt.data.lhotse import build_lhotse_dataloader, has_lhotse_source
from fastconformer_tdt.data.samplers import BalancedDurationBatchSampler
from fastconformer_tdt.preprocessing.features import AcousticFrontend
from fastconformer_tdt.preprocessing.text import IndonesianBPETokenizer
from fastconformer_tdt.training.metrics import compute_dual_cer_wer, compute_duration_stats
from fastconformer_tdt.training.runtime import log, unwrap_module


def decode_ids(ids: Sequence[int], tokenizer: Optional[IndonesianBPETokenizer]) -> str:
    if tokenizer is None:
        return " ".join(str(i) for i in ids)
    return tokenizer.decode(ids)


def extract_texts_from_batch(
    batch: Dict[str, Any],
    tokenizer: Optional[IndonesianBPETokenizer],
) -> List[str]:
    if "texts" in batch and batch["texts"] is not None:
        return [str(t) for t in batch["texts"]]
    targets = batch["targets"]
    target_lengths = batch["target_lengths"]
    out: List[str] = []
    for i in range(targets.shape[0]):
        tlen = int(target_lengths[i].item())
        out.append(decode_ids(targets[i, :tlen].tolist(), tokenizer))
    return out


def build_val_batches(
    model_cfg: FastConformerTDTConfig,
    train_cfg: TrainConfig,
    tokenizer: Optional[IndonesianBPETokenizer] = None,
    max_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Build an in-memory list of validation batches (CPU tensors) for deterministic eval."""
    limit = max_samples if max_samples is not None else train_cfg.val_max_samples
    text_mode = str(getattr(train_cfg, "text_mode", "pnc"))
    if text_mode == "auto":
        text_mode = "pnc"
    numbers_to_words = bool(getattr(train_cfg, "numbers_to_words", False))

    if has_lhotse_source(train_cfg, val=True):
        loader, _ = build_lhotse_dataloader(
            cuts_path=train_cfg.val_lhotse_cuts_path,
            shar_dir=train_cfg.val_lhotse_shar_dir,
            sample_rate=model_cfg.sample_rate,
            max_duration=train_cfg.val_batch_duration_sec,
            min_duration_sec=train_cfg.min_duration_sec,
            max_duration_sec=train_cfg.max_duration_sec,
            filter_ctc_invalid=False,
            tokenizer=tokenizer,
            num_buckets=getattr(train_cfg, "lhotse_num_buckets", 10),
            buffer_size=min(256, getattr(train_cfg, "lhotse_buffer_size", 2000)),
            shuffle=False,
            shuffle_shards=False,
            num_workers=0,
            pin_memory=False,
            text_mode=text_mode,
            numbers_to_words=numbers_to_words,
        )
    elif train_cfg.val_manifest_path:
        ds = ManifestDataset(
            manifest_path=train_cfg.val_manifest_path,
            sample_rate=model_cfg.sample_rate,
            min_duration_sec=train_cfg.min_duration_sec,
            max_duration_sec=train_cfg.max_duration_sec,
            tokenizer=tokenizer,
            text_mode=text_mode,
            numbers_to_words=numbers_to_words,
        )
        sampler = BalancedDurationBatchSampler(
            records=ds.records,
            max_batch_duration_sec=train_cfg.val_batch_duration_sec,
            alpha=1.0,
        )
        loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_tdt_batch, num_workers=0)
    else:
        ds = SyntheticSmokeDataset(
            num_samples=min(8, max(1, limit)),
            ctc_vocab_size=model_cfg.vocab_size,
            sample_rate=model_cfg.sample_rate,
            noise_prob=0.0,
        )
        loader = DataLoader(ds, batch_size=min(4, max(1, limit)), collate_fn=collate_tdt_batch)

    batches: List[Dict[str, Any]] = []
    seen = 0
    for batch in loader:
        batches.append(batch)
        seen += int(batch["waveforms"].shape[0])
        if limit and seen >= limit:
            break
    return batches


@torch.no_grad()
def evaluate_validation(
    model: torch.nn.Module,
    frontend: AcousticFrontend,
    val_batches: Sequence[Dict[str, Any]],
    tokenizer: Optional[IndonesianBPETokenizer],
    device: torch.device,
    durations: Sequence[int] = (0, 1, 2, 3, 4),
    tdt_chunk_size: Optional[int] = 4,
    num_samples_to_print: int = 3,
    is_main: bool = True,
) -> Dict[str, Any]:
    """Evaluate TDT loss, dual PnC/normalized WER & CER, blank_ratio, and duration_hist."""
    raw_model = unwrap_module(model)
    was_training = raw_model.training
    fe_training = frontend.training
    raw_model.eval()
    frontend.eval()

    total_loss = 0.0
    total_utts = 0
    all_refs: List[str] = []
    all_hyps: List[str] = []
    all_decode_results: List[Any] = []

    try:
        for batch in val_batches:
            wavs = batch["waveforms"].to(device, non_blocking=True)
            wav_lens = batch["waveform_lengths"].to(device, non_blocking=True)
            targets = batch["targets"].to(device, non_blocking=True)
            tgt_lens = batch["target_lengths"].to(device, non_blocking=True)

            feats, feat_lens = frontend(wavs, wav_lens)
            loss_out = raw_model.compute_loss(
                feats,
                feat_lens,
                targets,
                tgt_lens,
                tdt_chunk_size=tdt_chunk_size,
                reduction="sum",
            )
            bs = int(wavs.shape[0])
            total_loss += float(loss_out["loss"].item())
            total_utts += bs

            decode_results = raw_model.greedy_decode(feats, feat_lens)
            refs = extract_texts_from_batch(batch, tokenizer)
            hyps = [decode_ids(r.token_ids, tokenizer) for r in decode_results]

            all_refs.extend(refs)
            all_hyps.extend(hyps)
            all_decode_results.extend(decode_results)
    finally:
        raw_model.train(was_training)
        frontend.train(fe_training)

    dual = compute_dual_cer_wer(all_refs, all_hyps)
    dur_stats = compute_duration_stats(all_decode_results, durations=durations)
    mean_loss = total_loss / float(max(1, total_utts))

    samples = [
        {"ref": r, "hyp": h}
        for r, h in zip(all_refs[:num_samples_to_print], all_hyps[:num_samples_to_print])
    ]
    if is_main and samples:
        for idx, s in enumerate(samples, start=1):
            log(f"  [DEV #{idx}] REF: {s['ref']!r}")
            log(f"  [DEV #{idx}] HYP: {s['hyp']!r}")

    return {
        "tdt_loss": mean_loss,
        **dual,
        **dur_stats,
        "samples": samples,
    }
