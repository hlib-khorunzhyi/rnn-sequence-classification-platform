from dataclasses import dataclass

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, SI


@dataclass
class CallbackConfig:
    _target_: str = MISSING


@dataclass
class ModelCheckpointConfig(CallbackConfig):
    _target_: str = "lightning.pytorch.callback.ModelCheckpoint"
    dirname: str | None = "./data/pytorch-lightning"
    filename: str | None = None
    monitor: str | None = None
    verbose: bool = False
    save_last: bool | None = None
    save_top_k: int = 1
    mode: str = "min"
    auto_insert_metric_name: bool = False
    save_weights_only: bool = False
    every_n_train_steps: int | None = None
    train_time_interval: str | None = None
    every_n_epochs: int | None = None
    save_on_train_epoch_end: bool | None = None


@dataclass
class BestModelCheckpointConfig(ModelCheckpointConfig):
    dirpath: str | None = SI("${infrastructure.mlflow.artifact_uri}/best-checkpoints/")
    monitor: str = MISSING
    save_last: bool | None = True
    save_top_k: int = 2
    mode: str = MISSING


@dataclass
class LastModelCheckpointConfig(ModelCheckpointConfig):
    dirpath: str | None = SI("${infrastructure.mlflow.artifact_uri}/last-checkpoints/")
    every_n_train_steps = SI("${save_last_checkpoint_every_n_train_steps}")
    save_last: bool | None = True
    filename: str | None = "checkpoint-{epoch}"
    save_top_k: int = -1


@dataclass
class LearningRateMonitorConfig(CallbackConfig):
    _target_: str = "lightning.pytorch.callbacks.LearningRateMonitor"
    logging_interval: str = "step"


def setup_config() -> None:
    cs = ConfigStore.instance()

    cs.store(
        name="best_model_checkpoint_schema",
        group="tasks/trainer/callbacks",
        node=BestModelCheckpointConfig,
    )
    cs.store(
        name="last_model_checkpoint_schema",
        group="tasks/trainer/callbacks",
        node=LastModelCheckpointConfig,
    )
    cs.store(
        name="learning_rate_monitor_schema",
        group="tasks/trainer/callbacks",
        node=LearningRateMonitorConfig,
    )
