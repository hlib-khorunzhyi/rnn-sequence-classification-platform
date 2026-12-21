from dataclasses import dataclass

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from config_schemas.tokenization.model_schema import ModelConfig
from src.config_schemas.training import (
    loss_schemas,
    optimizer_schemas,
    scheduler_schemas,
)


@dataclass
class TrainingLightningModuleConfig:
    _target_: str = MISSING
    model: ModelConfig = MISSING
    loss: loss_schemas.LossFuncitonConfig = MISSING
    optimizer: optimizer_schemas.OptimizerConfig = MISSING
    scheduler: scheduler_schemas.LightningSchedulerConfig | None = None


@dataclass
class BinaryTextClassificationTrainingLightningModuleConfig(
    TrainingLightningModuleConfig
):
    _target_: str = (
        "src.training.lightning_modules.binary_text_classifcation.BinaryTextClassificationTrainingLightningModule"
    )


def setup_config() -> None:
    loss_schemas.setup_config()
    optimizer_schemas.setup_config()
    scheduler_schemas.setup_config()

    cs = ConfigStore.instance()

    cs.store(
        name="binary_text_classification_training_lightning_module_schema",
        group="tasks/lightning_module",
        node=BinaryTextClassificationTrainingLightningModuleConfig,
    )
