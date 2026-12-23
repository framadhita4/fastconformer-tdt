"""Experiment tracking loggers (JSONL, TensorBoard, Comet ML)."""

import json
import os
from typing import Any, Dict, Optional, Tuple

from fastconformer_tdt.training.runtime import log


def init_loggers(
    train_cfg: Any,
    model_cfg: Any,
    is_main: bool,
    stage_tag: str = "TDT",
) -> Tuple[Optional[Any], Optional[Any]]:
    """Initialize TensorBoard and Comet ML loggers on the main rank."""
    tb_writer = None
    comet_exp = None
    if not is_main:
        return tb_writer, comet_exp

    use_tb = getattr(train_cfg, "tensorboard_enabled", None)
    if use_tb is None:
        use_tb = getattr(train_cfg, "use_tensorboard", False)
    if use_tb:
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb_dir = os.path.join(train_cfg.output_dir, "tb")
            tb_writer = SummaryWriter(log_dir=tb_dir)
            log(f"[{stage_tag}] TensorBoard logging enabled: {tb_dir}")
        except ImportError:
            log(f"[{stage_tag}] TensorBoard not installed; skipping TensorBoard logging.")

    use_comet = getattr(train_cfg, "comet_enabled", None)
    if use_comet is None:
        use_comet = getattr(train_cfg, "use_comet", False)
    if use_comet:
        try:
            import comet_ml

            project_name = getattr(train_cfg, "comet_project_name", None) or getattr(
                train_cfg, "comet_project", "fastcomformer-tdt"
            )
            exp_kwargs: Dict[str, Any] = {
                "project_name": project_name,
                "auto_metric_logging": False,
            }
            workspace = getattr(train_cfg, "comet_workspace", None)
            if workspace:
                exp_kwargs["workspace"] = workspace

            exp_key = getattr(train_cfg, "comet_experiment_key", None)
            if exp_key:
                comet_exp = comet_ml.ExistingExperiment(
                    previous_experiment=exp_key,
                    **exp_kwargs,
                )
                log(f"[{stage_tag}] Resumed Comet ML experiment: {exp_key}")
            else:
                comet_exp = comet_ml.Experiment(**exp_kwargs)
                if hasattr(comet_exp, "get_key"):
                    train_cfg.comet_experiment_key = comet_exp.get_key()
                    log(
                        f"[{stage_tag}] Comet ML experiment started: "
                        f"project={project_name}, key={train_cfg.comet_experiment_key}"
                    )

            params = {
                **{f"model/{k}": v for k, v in vars(model_cfg).items()},
                **{f"train/{k}": v for k, v in vars(train_cfg).items()},
            }
            comet_exp.log_parameters(params)
        except ImportError:
            log(f"[{stage_tag}] comet_ml not installed; skipping Comet ML logging.")
        except Exception as exc:
            log(f"[{stage_tag}] Failed to initialize Comet ML ({exc}); skipping Comet ML logging.")

    return tb_writer, comet_exp


def log_metrics(
    metrics_dict: Dict[str, float],
    step: int,
    jsonl_path: str,
    tb_writer: Optional[Any] = None,
    comet_exp: Optional[Any] = None,
) -> None:
    """Append metrics to JSONL and forward scalars to TensorBoard / Comet ML."""
    parent = os.path.dirname(os.path.abspath(jsonl_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    record = {"step": step, **metrics_dict}
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    if tb_writer is not None:
        for k, v in metrics_dict.items():
            tb_writer.add_scalar(k, v, step)
        tb_writer.flush()
    if comet_exp is not None:
        comet_exp.log_metrics(metrics_dict, step=step)


def close_loggers(
    tb_writer: Optional[Any] = None,
    comet_exp: Optional[Any] = None,
) -> None:
    """Flush and close TensorBoard / Comet ML handles cleanly."""
    if tb_writer is not None:
        try:
            tb_writer.flush()
            tb_writer.close()
        except Exception:
            pass
    if comet_exp is not None:
        try:
            comet_exp.end()
        except Exception:
            pass
