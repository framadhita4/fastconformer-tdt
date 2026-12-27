"""Atomic checkpoint serialization, periodic step rotation, and resume discovery."""

import os
import re
import weakref
from typing import Any, Dict, List, Optional, Tuple

import lightning.fabric as lf
import torch

from fastconformer_tdt.config import FastConformerTDTConfig, TrainConfig
from fastconformer_tdt.training.runtime import log, unwrap_module

_SAFE_CHECKPOINT_GLOBALS = (
    FastConformerTDTConfig,
    TrainConfig,
)

_STEP_CKPT_RE = re.compile(r"^step_(\d+)\.pt$")
_UNCHECKPOINTABLE_SAMPLERS: "weakref.WeakSet[Any]" = weakref.WeakSet()


def list_step_checkpoints(output_dir: str) -> List[Tuple[int, str]]:
    """Return `(step, path)` pairs for `step_*.pt` checkpoints in `output_dir`, sorted ascending by step."""
    if not output_dir or not os.path.isdir(output_dir):
        return []
    found: List[Tuple[int, str]] = []
    for name in os.listdir(output_dir):
        match = _STEP_CKPT_RE.match(name)
        if not match:
            continue
        full_path = os.path.join(output_dir, name)
        if os.path.isfile(full_path):
            found.append((int(match.group(1)), full_path))
    found.sort(key=lambda item: item[0])
    return found


def find_latest_checkpoint(output_dir: str) -> Optional[str]:
    """Return `<output_dir>/last.pt` if present, else the highest-step `step_*.pt` checkpoint."""
    if not output_dir or not os.path.isdir(output_dir):
        return None
    last_ckpt_path = os.path.join(output_dir, "last.pt")
    if os.path.isfile(last_ckpt_path):
        return last_ckpt_path
    step_ckpts = list_step_checkpoints(output_dir)
    if step_ckpts:
        return step_ckpts[-1][1]
    return None


def prune_old_checkpoints(
    output_dir: str,
    max_checkpoints: int,
    is_main: bool = True,
) -> List[str]:
    """Delete oldest `step_*.pt` checkpoints so at most `max_checkpoints` remain.

    Never deletes `last.pt` or `best.pt`. Returns removed file paths.
    """
    if not is_main or max_checkpoints <= 0:
        return []
    step_ckpts = list_step_checkpoints(output_dir)
    excess = len(step_ckpts) - int(max_checkpoints)
    if excess <= 0:
        return []
    removed: List[str] = []
    for _, path in step_ckpts[:excess]:
        try:
            os.remove(path)
            removed.append(path)
            log(f"[Checkpoint] Pruned old checkpoint: {path}")
        except OSError as exc:
            log(f"[Checkpoint WARNING] Failed to remove old checkpoint {path}: {exc}")
    return removed


def extract_sampler_state_dict(
    sampler: Optional[Any],
    is_main: bool = True,
) -> Optional[Dict[str, Any]]:
    """Return `sampler.state_dict()` when supported, or None if the sampler cannot be checkpointed."""
    if sampler is None or not hasattr(sampler, "state_dict") or not hasattr(sampler, "load_state_dict"):
        return None
    if getattr(sampler, "constraint", None) is not None:
        if is_main and sampler not in _UNCHECKPOINTABLE_SAMPLERS:
            try:
                _UNCHECKPOINTABLE_SAMPLERS.add(sampler)
            except TypeError:
                pass
            log(
                "[Checkpoint] Sampler uses a Lhotse constraint; skipping sampler state_dict "
                "(model/optimizer/scheduler will still be saved, and resume will rotate data_seed)."
            )
        return None
    try:
        return sampler.state_dict()
    except (RuntimeError, NotImplementedError, AssertionError, ValueError) as exc:
        if is_main and sampler not in _UNCHECKPOINTABLE_SAMPLERS:
            try:
                _UNCHECKPOINTABLE_SAMPLERS.add(sampler)
            except TypeError:
                pass
            log(
                f"[Checkpoint WARNING] Skipping sampler state_dict ({exc}); "
                f"model/optimizer checkpoint will still be saved."
            )
        return None


def atomic_torch_save(payload: Dict[str, Any], path: str) -> None:
    """Write checkpoint atomically via `<path>.tmp` -> `os.replace`."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def save_checkpoint(
    path: str,
    model: Any,
    model_cfg: FastConformerTDTConfig,
    train_cfg: TrainConfig,
    optimizer: Optional[Any] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    global_step: int = 0,
    best_val_wer: float = float("inf"),
    epoch: int = 0,
    sampler: Optional[Any] = None,
    fabric: Optional[lf.Fabric] = None,
    extra_state: Optional[Dict[str, Any]] = None,
) -> None:
    """Save a training/resume checkpoint atomically via Fabric (or fallback)."""
    if fabric is not None:
        state: Dict[str, Any] = {
            "model_state_dict": model,
            "model_config": model_cfg,
            "train_config": train_cfg,
            "global_step": global_step,
            "best_val_wer": best_val_wer,
            "epoch": epoch,
        }
        if extra_state:
            state.update(extra_state)
        if optimizer is not None:
            state["optimizer_state_dict"] = optimizer
        if scheduler is not None:
            state["scheduler_state_dict"] = scheduler
        precision_plugin = fabric.strategy.precision
        if hasattr(precision_plugin, "state_dict") and precision_plugin.state_dict():
            state["precision_state_dict"] = precision_plugin
        sampler_state = extract_sampler_state_dict(sampler, is_main=fabric.is_global_zero)
        if sampler_state is not None:
            state["sampler_state_dict"] = sampler_state
        fabric.save(path, state)
        return

    raw_model = unwrap_module(model)
    payload: Dict[str, Any] = {
        "model_state_dict": raw_model.state_dict(),
        "model_config": model_cfg,
        "train_config": train_cfg,
        "global_step": global_step,
        "best_val_wer": best_val_wer,
        "epoch": epoch,
    }
    if extra_state:
        payload.update(extra_state)
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    sampler_state = extract_sampler_state_dict(sampler, is_main=True)
    if sampler_state is not None:
        payload["sampler_state_dict"] = sampler_state
    atomic_torch_save(payload, path)


def load_checkpoint(
    fabric: lf.Fabric,
    path: str,
    state: Optional[Dict[str, Any]] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Load a Fabric checkpoint with repo config classes allowlisted for PyTorch >= 2.6 weights_only=True."""
    safe_globals = getattr(torch.serialization, "safe_globals", None)
    if safe_globals is not None:
        with safe_globals(list(_SAFE_CHECKPOINT_GLOBALS)):
            return fabric.load(path, state=state, strict=strict)
    return fabric.load(path, state=state, strict=strict)


def load_model_weights(
    fabric: lf.Fabric,
    path: str,
    model: torch.nn.Module,
    strict: bool = True,
) -> Dict[str, Any]:
    """Load only model weights from a checkpoint (e.g., averaged/SWA `.pt`) without optimizer state."""
    ckpt = load_checkpoint(fabric, path, state=None, strict=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"Expected checkpoint dict from {path}, got {type(ckpt).__name__}")
    raw_sd = ckpt.get("model_state_dict", ckpt.get("model", ckpt.get("state_dict", ckpt)))
    if not isinstance(raw_sd, dict):
        raise ValueError(f"Expected model state_dict mapping in {path}, got {type(raw_sd).__name__}")
    cleaned_sd = {
        k.removeprefix("_orig_mod.").removeprefix("module."): v
        for k, v in raw_sd.items()
        if isinstance(v, torch.Tensor)
    }
    if not cleaned_sd:
        raise ValueError(f"No tensor parameters found in checkpoint: {path}")
    unwrap_module(model).load_state_dict(cleaned_sd, strict=strict)
    return ckpt
