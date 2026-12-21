from dataclasses import dataclass

from hydra.core.config_store import ConfigStore
from omegaconf import SI

from src.config_schemas.data_module import data_module_schemas
from src.config_schemas.trainer import trainer_schemas
from src.config_schemas.training.base_schemas import TaskConfig


@dataclass
class TrainingTaskConfig(TaskConfig):
    best_training_checkpoint: str = SI(
        "${infrastructure.mlflow.artifact_uri}/best-checkpoints/"
    )
    last_training_checkpoint: str = SI(
        "${infrastructure.mlflow.artifact_uri}/last-checkpoints/"
    )


@dataclass
class CommonTrainingTaskConfig(TrainingTaskConfig):
    _target_: str = "src.training.tasks.common_training_task.CommonTrainingTask"


def setup_config() -> None:
    data_module_schemas.setup_config()
    trainer_schemas.setup_config()
    cs = ConfigStore.instance()

    cs.store(
        name="common_training_task_schema",
        group="tasks",
        node=CommonTrainingTaskConfig,
    )
