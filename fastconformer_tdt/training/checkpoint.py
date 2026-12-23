"""Atomic checkpoint serialization utilities (Lightning Fabric + fallback)."""

import os
import weakref
from typing import Any, Dict, Optional

import lightning.fabric as lf
import torch

from fastconformer_tdt.config import TrainConfig, FastConformerTDTConfig
from fastconformer_tdt.training.runtime import log, unwrap_module

_SAFE_CHECKPOINT_GLOBALS = (
    FastConformerTDTConfig,
    TrainConfig,
)

_UNCHECKPOINTABLE_SAMPLERS: "weakref.WeakSet[Any]" = weakref.WeakSet()


def extract_sampler_state_dict(
    sampler: Optional[Any],
    is_main: bool = True,
) -> Optional[Dict[str, Any]]:
    """Return `sampler.state_dict()` when supported, or None if the sampler cannot be checkpointed."""
    if sampler is None or not hasattr(sampler, "state_dict") or not hasattr(sampler, "load_state_dict"):
        return None
    if getattr(sampler, "constraint", None) is not None:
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
) -> None:
    """Save a Stage 1 training/resume checkpoint atomically via Fabric (or fallback)."""
    if fabric is not None:
        state: Dict[str, Any] = {
            "model_state_dict": model,
            "model_config": model_cfg,
            "train_config": train_cfg,
            "global_step": global_step,
            "best_val_wer": best_val_wer,
            "epoch": epoch,
        }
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
