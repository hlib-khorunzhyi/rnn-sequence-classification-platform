from dataclasses import dataclass
from typing import Any

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, SI


@dataclass
class LoggerConfig:
    _target_: str = MISSING


@dataclass
class MLFlowLoggerConfig(LoggerConfig):
    _target_: str = "lightning.pytorch.loggers.mlflow.MLFlowLogger"
    experiment_name: str = SI("${infrastructure.mlflow.experiment_name}")
    run_name: str | None = SI("i${nfrastructure.mlflow.run_name}")
    tracking_uri: str | None = SI(
        "${infrastructure.mlflow.mlflow_internal_tracking_uri}"
    )
    tags: dict[str, Any] | None = None
    save_dir: str | None = None
    prefix: str = ""
    artifact_location: str | None = None
    run_id: str | None = SI("${infrastructure.mlflow.run_id}")


def setup_config() -> None:
    cs = ConfigStore.instance()
    cs.store(
        name="mlflow_logger_schema",
        group="tasks/trainer/logger",
        node=MLFlowLoggerConfig,
    )
