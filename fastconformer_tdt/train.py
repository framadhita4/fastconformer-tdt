"""Unified Hydra entrypoint for FastConformer-TDT training."""

import hydra
from omegaconf import DictConfig

from fastconformer_tdt.hydra_config import register_configs, to_dataclass_instances
from fastconformer_tdt.training.train_tdt import train_tdt

register_configs()


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    model_cfg, train_cfg, _ = to_dataclass_instances(cfg)
    train_tdt(model_cfg, train_cfg)


if __name__ == "__main__":
    main()
