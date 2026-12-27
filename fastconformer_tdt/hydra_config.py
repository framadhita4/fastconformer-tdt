"""Hydra ConfigStore structured schemas for FastConformer-TDT."""

from dataclasses import dataclass, field
from typing import Any, Optional, Tuple

from fastconformer_tdt.config import FastConformerTDTConfig, TrainConfig


@dataclass
class DataConfig:
    """Data source configuration (defaults to streaming Lhotse Shar PnC)."""

    source: str = "lhotse_shar"
    manifest_path: Optional[str] = None
    val_manifest_path: Optional[str] = None
    shard_urls: Optional[str] = None
    val_shard_urls: Optional[str] = None
    lhotse_cuts_path: Optional[str] = None
    lhotse_recordings_path: Optional[str] = None
    lhotse_supervisions_path: Optional[str] = None
    lhotse_shar_dir: Optional[str] = None
    val_lhotse_cuts_path: Optional[str] = None
    val_lhotse_shar_dir: Optional[str] = None
    tokenizer_path: Optional[str] = None
    text_mode: str = "pnc"
    numbers_to_words: bool = False
    corpus_weights: Optional[str] = None


@dataclass
class AppConfig:
    """Top-level composed Hydra configuration."""

    model: FastConformerTDTConfig = field(default_factory=FastConformerTDTConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)


def register_configs() -> None:
    """Register structured config schemas with Hydra's ConfigStore."""
    from hydra.core.config_store import ConfigStore

    cs = ConfigStore.instance()
    cs.store(name="config_schema", node=AppConfig)
    cs.store(group="model", name="default_schema", node=FastConformerTDTConfig)
    cs.store(group="train", name="default_schema", node=TrainConfig)
    cs.store(group="train", name="overfit_schema", node=TrainConfig.overfit())
    cs.store(group="train", name="mini_schema", node=TrainConfig.mini_50h())
    cs.store(group="train", name="full_schema", node=TrainConfig.full())
    cs.store(group="train", name="finetune_schema", node=TrainConfig.finetune())
    cs.store(group="data", name="default_schema", node=DataConfig)


def to_dataclass_instances(cfg: Any) -> Tuple[FastConformerTDTConfig, TrainConfig, DataConfig]:
    """Convert a Hydra DictConfig into typed Python dataclasses."""
    from omegaconf import OmegaConf

    raw_model = OmegaConf.to_container(cfg.model, resolve=True)
    raw_train = OmegaConf.to_container(cfg.train, resolve=True)
    raw_data = OmegaConf.to_container(cfg.data, resolve=True)

    # Convert YAML lists back to tuples where dataclass expects Tuple
    for key in ("subsampling_layers", "durations"):
        if key in raw_model and isinstance(raw_model[key], list):
            raw_model[key] = tuple(raw_model[key])
    for key in (
        "adamw_betas",
        "freq_mask_num_choices",
        "time_mask_num_range",
        "snr_db_range",
        "speed_perturb_factors",
        "lowpass_freq_range",
        "volume_scale_range",
    ):
        if key in raw_train and isinstance(raw_train[key], list):
            raw_train[key] = tuple(raw_train[key])

    model_cfg = FastConformerTDTConfig(**raw_model)
    train_cfg = TrainConfig(**raw_train)
    data_cfg = DataConfig(**raw_data)

    # Mirror data source fields into TrainConfig for training entrypoint ergonomics
    for fld in (
        "manifest_path",
        "val_manifest_path",
        "shard_urls",
        "val_shard_urls",
        "lhotse_cuts_path",
        "lhotse_recordings_path",
        "lhotse_supervisions_path",
        "lhotse_shar_dir",
        "val_lhotse_cuts_path",
        "val_lhotse_shar_dir",
        "tokenizer_path",
        "corpus_weights",
        "text_mode",
        "numbers_to_words",
    ):
        val = getattr(data_cfg, fld, None)
        if val is not None and getattr(train_cfg, fld, None) in (None, "pnc", False):
            setattr(train_cfg, fld, val)
    return model_cfg, train_cfg, data_cfg
