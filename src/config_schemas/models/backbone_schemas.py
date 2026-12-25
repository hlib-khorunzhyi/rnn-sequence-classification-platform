from dataclasses import dataclass, field

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from src.config_schemas.data_module import transformations_schema


@dataclass
class BackboneConfig:
    _target_: str = MISSING
    transformation: transformations_schema.TransformationConfig = MISSING


@dataclass
class HuggingFaceBackboneConfig(BackboneConfig):
    _target_: str = "src.models.backbones.HuggingFaceBackbone"
    pretrained_model_name_or_path: str = MISSING
    pretrained: bool = False
    model_type: str | None = None


@dataclass
class BertTinyHuggingFaceBackboneConfig(HuggingFaceBackboneConfig):
    pretrained_model_name_or_path: str = "prajjwal1/bert-tiny"
    transformation: transformations_schema.TransformationConfig = field(
        default_factory=transformations_schema.CustomHuggingFaceTokenizationTranformaitonConfig
    )
    model_type: str = "bert"


def setup_config() -> None:
    transformations_schema.setup_config()

    cs = ConfigStore.instance()
    cs.store(
        name="hugging_face_backbone_schema",
        group="tasks/lightning_module/model/backbone",
        node=HuggingFaceBackboneConfig,
    )
