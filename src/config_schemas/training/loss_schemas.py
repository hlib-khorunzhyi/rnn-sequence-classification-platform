from dataclasses import dataclass

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING


@dataclass
class LossFuncitonConfig:
    _target_: str = MISSING


@dataclass
class BCEWithLogitsLossConfig(LossFuncitonConfig):
    _target_: str = "src.training.loss_function.BCEWithLogitsLoss"
    reduction: str = "mean"


def setup_config() -> None:
    cs = ConfigStore.instance()
    cs.store(
        name="bce_with_logits_loss_schema",
        group="tasks/lightning_module/loss",
        node=BCEWithLogitsLossConfig,
    )
