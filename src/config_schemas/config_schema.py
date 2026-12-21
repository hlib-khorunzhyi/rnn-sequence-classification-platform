from dataclasses import field

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING
from pydantic.dataclasses import dataclass

from config_schemas.data_module import data_module_schemas
from src.config_schemas import (
    data_processing_config_schema,
    dvc_config_schema,
    tokenizer_training_token_schema,
)
from src.config_schemas.infrastructure import infrastructure_schemas
from src.config_schemas.training import base_schemas, training_task_schemas


@dataclass
class Config:
    version_data: dvc_config_schema.DVCConfig = field(
        default_factory=dvc_config_schema.DVCConfig
    )
    process_data: data_processing_config_schema.DataProcessingConfig = field(
        default_factory=data_processing_config_schema.DataProcessingConfig
    )
    infrastructure: infrastructure_schemas.InfrastructureConfig = field(
        default_factory=infrastructure_schemas.InfrastructureConfig
    )

    train_tokenizer: tokenizer_training_token_schema.TokenaizerTrainingConfig = field(
        default_factory=tokenizer_training_token_schema.TokenaizerTrainingConfig
    )

    data_module: data_module_schemas.TextClassificationDataModuleConfig = field(
        default_factory=data_module_schemas.TextClassificationDataModuleConfig
    )

    save_last_checkpoint_every_n_train_steps: int = 500
    seed: int = 1234
    tasks: dict[str, base_schemas.TaskConfig] = MISSING


def setup_config() -> None:
    dvc_config_schema.setup_config()

    data_processing_config_schema.setup_config()
    tokenizer_training_token_schema.setup_config()

    infrastructure_schemas.setup_config()
    training_task_schemas.setup_config()
    data_module_schemas.setup_config()

    cs = ConfigStore.instance()
    cs.store(name="config_schema", node=Config)
