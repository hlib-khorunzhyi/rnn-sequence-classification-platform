from dataclasses import dataclass

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING


@dataclass
class AdapterConfig:
    _target_: str = MISSING


@dataclass
class MLPWithPoolingConfig(AdapterConfig):
    _target_: str = "src.models.adapters.MLPWithPooling"
    output_feature_sizes: list[int] = MISSING
    biases: list[bool] | None = None
    activation_fns: list[str | None] | None = None
    dropout_drop_probs: list[float] | None = None
    batch_norms: list[bool] | None = None
    order: str = "LABDN"
    standardize_input: bool = True
    pooling_method: str | None = None
    output_attribute_to_use: str | None = None


def setup_config() -> None:
    cs = ConfigStore.instance()
    cs.store(
        name="mlp_with_pooling_schema",
        group="tasks/lightning_module/model/adapter",
        node=MLPWithPoolingConfig,
    )
