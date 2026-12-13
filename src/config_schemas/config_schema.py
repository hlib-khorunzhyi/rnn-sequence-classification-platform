from dataclasses import field

from hydra.core.config_store import ConfigStore
from pydantic.dataclasses import dataclass

from config_schemas.data_modules import data_module_schema
from src.config_schemas import (
    data_processing_config_schema,
    dvc_config_schema,
    tokenizer_training_token_schema,
)
from src.config_schemas.infrastructure import infrastructure_configs
from config_schemas.data_modules import transformations_schema

@dataclass
class Config:
    version_data: dvc_config_schema.DVCConfig = field(
        default_factory=dvc_config_schema.DVCConfig
    )
    process_data: data_processing_config_schema.DataProcessingConfig = field(
        default_factory=data_processing_config_schema.DataProcessingConfig
    )
    infrastructure: infrastructure_configs.InfrastructureConfig = field(
        default_factory=infrastructure_configs.InfrastructureConfig
    )
    
    train_tokenizer: tokenizer_training_token_schema.TokenaizerTrainingConfig = field(
        default_factory=tokenizer_training_token_schema.TokenaizerTrainingConfig
    )

    data_module: data_module_schema.TextClassificationDataModuleConfig = field(
        default_factory=data_module_schema.TextClassificationDataModuleConfig
    )


def setup_config() -> None:
    dvc_config_schema.setup_config()
    data_processing_config_schema.setup_config()
    tokenizer_training_token_schema.setup_config()
    infrastructure_configs.setup_config()
    data_module_schema.setup_config()

    cs = ConfigStore.instance()
    cs.store(name="config_schema", node=Config)
