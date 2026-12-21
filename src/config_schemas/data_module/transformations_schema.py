from dataclasses import dataclass

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING


@dataclass
class TransformationConfig:
    _target_: str = MISSING


@dataclass
class HuggingFaceTokenizationTranformaitonConfig(TransformationConfig):
    _target_: str = "src.data_modules.transformation.HuggingFaceTokenization"
    pretrained_tokenizer_name_or_path: str = MISSING
    max_sequence_length: int = MISSING


def setup_config() -> None:
    cs = ConfigStore.instance()
    cs.store(
        name="hugging_face_tokenizetion_transformation_schema",
        group="tasks/data_module/transformation",
        node=HuggingFaceTokenizationTranformaitonConfig,
    )
