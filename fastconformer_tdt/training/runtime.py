"""Shared runtime helpers: Lightning Fabric setup, precision resolution, frontend builder, and logging."""

import os
import sys
from typing import Any, Callable, Optional, Tuple, TypeVar

import lightning.fabric as lf
import torch
import torch.nn as nn

from fastconformer_tdt.augmentation.spec_augment import SpecAugment
from fastconformer_tdt.config import TrainConfig, FastConformerTDTConfig
from fastconformer_tdt.preprocessing.features import AcousticFrontend

T = TypeVar("T")


def enable_line_buffering() -> None:
    """Ensure stdout/stderr flush per line even inside notebook/piped subprocesses."""
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(line_buffering=True)
            except Exception:
                pass


def log(msg: str) -> None:
    """Print log message with immediate flush for real-time notebook visibility."""
    print(msg, flush=True)


def format_duration(seconds: float) -> str:
    """Format elapsed/ETA seconds into a compact human-readable string."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h{minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def _parse_cuda_device_index(device_arg: Optional[str]) -> int:
    if device_arg and ":" in device_arg:
        try:
            return int(device_arg.split(":", 1)[1])
        except ValueError:
            return 0
    return int(os.environ.get("LOCAL_RANK", "0"))


def resolve_fabric_precision(device_arg: Optional[str], use_amp: bool, amp_dtype: str) -> str:
    """Map `(device_arg, use_amp, amp_dtype)` to a Lightning Fabric precision string."""
    is_cpu = device_arg is not None and device_arg.lower().startswith("cpu")
    if is_cpu or not torch.cuda.is_available() or not use_amp or amp_dtype == "fp32":
        return "32-true"

    if amp_dtype == "bf16":
        return "bf16-mixed"
    if amp_dtype == "fp16":
        return "16-mixed"

    if amp_dtype == "auto":
        dev_idx = _parse_cuda_device_index(device_arg)
        major, _ = torch.cuda.get_device_capability(dev_idx)
        return "bf16-mixed" if major >= 8 else "16-mixed"

    raise ValueError(f"Unsupported amp_dtype={amp_dtype!r}; expected 'auto', 'bf16', 'fp16', or 'fp32'.")


def create_fabric(
    device_arg: Optional[str] = None,
    use_amp: bool = True,
    amp_dtype: str = "fp16",
    strategy: str = "auto",
    devices: Optional[Any] = None,
) -> lf.Fabric:
    """Construct a configured `lightning.fabric.Fabric` instance."""
    precision = resolve_fabric_precision(device_arg=device_arg, use_amp=use_amp, amp_dtype=amp_dtype)

    in_dist_launch = (
        int(os.environ.get("WORLD_SIZE", "1")) > 1
        or int(os.environ.get("LT_CLI_USED", "0")) > 0
    )

    if device_arg is not None and device_arg.lower().startswith("cpu"):
        accelerator = "cpu"
        resolved_devices: Any = devices if devices is not None else 1
    elif device_arg is not None and device_arg.lower().startswith("cuda"):
        accelerator = "cuda"
        if devices is not None:
            resolved_devices = devices
        elif ":" in device_arg:
            resolved_devices = [_parse_cuda_device_index(device_arg)]
        elif in_dist_launch:
            resolved_devices = "auto"
        else:
            resolved_devices = 1
    else:
        accelerator = "auto"
        if devices is not None:
            resolved_devices = devices
        elif in_dist_launch:
            resolved_devices = "auto"
        else:
            resolved_devices = 1

    return lf.Fabric(
        accelerator=accelerator,
        strategy=strategy,
        devices=resolved_devices,
        precision=precision,
    )


def launch_fabric(fabric: lf.Fabric, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Run `fn(fabric, *args, **kwargs)` handling both direct Python calls and `fabric run` CLI."""
    if getattr(fabric, "_launched", False):
        return fn(fabric, *args, **kwargs)
    return fabric.launch(fn, *args, **kwargs)


def unwrap_module(module: nn.Module) -> nn.Module:
    """Unwrap `_FabricModule` / `DDP` wrappers down to the underlying `nn.Module`."""
    while hasattr(module, "module"):
        module = module.module  # type: ignore[assignment]
    return module


def resolve_resume_path(output_dir: str, resume_from: Optional[str]) -> Optional[str]:
    """Resolve `'auto'`/`'latest'` or a checkpoint directory to `last.pt` or latest `step_*.pt`."""
    if not resume_from:
        return None
    if resume_from in ("auto", "latest") or os.path.isdir(resume_from):
        search_dir = output_dir if resume_from in ("auto", "latest") else resume_from
        from fastconformer_tdt.training.checkpoint import find_latest_checkpoint

        return find_latest_checkpoint(search_dir)
    return resume_from


def build_frontend(
    model_cfg: FastConformerTDTConfig,
    base_cfg: TrainConfig,
    device: torch.device,
    include_spec_augment: bool = True,
) -> Tuple[AcousticFrontend, Optional[SpecAugment]]:
    """Construct `AcousticFrontend` (and optional `SpecAugment`) on `device`."""
    spec_aug: Optional[SpecAugment] = None
    if include_spec_augment and base_cfg.spec_augment_enabled:
        spec_aug = SpecAugment(
            freq_mask_max=base_cfg.freq_mask_max,
            freq_mask_num_choices=base_cfg.freq_mask_num_choices,
            freq_mask_skip_prob=base_cfg.freq_mask_skip_prob,
            time_mask_max=base_cfg.time_mask_max,
            time_mask_max_ratio=getattr(base_cfg, "time_mask_max_ratio", 0.05),
            time_mask_width_ratio=base_cfg.time_mask_width_ratio,
            time_mask_num_range=base_cfg.time_mask_num_range,
        )

    frontend = AcousticFrontend(
        sample_rate=model_cfg.sample_rate,
        n_mels=model_cfg.n_mels,
        n_fft=model_cfg.n_fft,
        win_length=model_cfg.win_length,
        hop_length=model_cfg.hop_length,
        frame_stack=model_cfg.frame_stack,
        spec_augment=spec_aug,
        delta_win_length=model_cfg.delta_win_length,
        logmel_floor_db=model_cfg.logmel_floor_db,
        causal=False,
    ).to(device)
    return frontend, spec_aug
