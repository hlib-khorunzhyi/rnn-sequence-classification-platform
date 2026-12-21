from dataclasses import dataclass

from omegaconf import MISSING

from src.config_schemas.data_module import data_module_schemas
from src.config_schemas.trainer import trainer_schemas


@dataclass
class LightningModuleConfig:
    _target_: str = MISSING


@dataclass
class TaskConfig:
    _target_: str = MISSING
    name: str = MISSING
    data_module: data_module_schemas.DataModuleConfig = MISSING
    lightning_module: LightningModuleConfig = MISSING
    trainer: trainer_schemas.TrainerConfig = MISSING
