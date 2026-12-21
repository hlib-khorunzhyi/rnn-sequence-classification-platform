from dataclasses import dataclass, field
from typing import Any

from hydra.core.config_store import ConfigStore

from src.config_schemas.trainer import callback_schemas, logger_schemas


@dataclass
class TrainerConfig:
    _target_: str = "lightning.pytorch.trainer.trainer.Trainer"
    accelerator: str = "auto"
    strategy: Any = "ddp_find_unused_parameters_true"
    devices: Any = "auto"
    num_nodes: int = 1  # SI("${infrastructure.vm_config.node_cound}")
    precision: int | str | None = "16-mixed"
    logger: list[logger_schemas.LoggerConfig] | None = field(default_factory=list)
    # _logger_dict: dict[str, logger_schema.LoggerConfig] = field(default_factory=dict)
    callbacks: list[callback_schemas.CallbackConfig] | None = field(
        default_factory=list
    )
    # _callbacks_dict: dict[str, callbacks_schema.CallbackConfig] = field(default_factory=dict)
    fast_dev_run: int | bool = False
    max_epochs: int | None = None
    min_epochs: int | None = None
    max_steps: int = -1
    min_steps: int | None = None
    max_time: int | None = None
    limit_train_batches: int | float | None = None
    limit_val_batches: int | float | None = None
    limit_test_batches: int | float | None = None
    limit_predict_batches: int | float | None = None
    overfit_batches: int | float = 0.0
    val_check_interval: float | None = 1
    check_val_every_n_epoch: int | None = 1
    num_sanity_val_steps: int | None = 2
    log_every_n_steps: int | None = 50
    enable_checkpointing: bool | None = True
    enable_progress_bar: bool | None = True
    enable_model_summary: bool | None = True
    accumulate_grad_batches: int = 1
    gradient_clip_val: int | float | None = 5
    gradient_clip_algorithm: str | None = "value"
    deterministic: bool | str | None = None
    benchmark: bool | None = None
    inference_mode: bool = True
    use_distributed_sampler: bool = True
    profiler: Any = None
    detect_anomaly: bool = False
    barebones: bool = False
    plugins: Any = None
    sync_batchnorm: bool = True
    reload_dataloaders_every_n_epochs: int = 0
    default_root_dir: str | None = "./data/pytorch-lightning"
    enable_autolog_hparams: bool = True
    model_registry: str | None = None


def setup_config() -> None:
    logger_schemas.setup_config()
    callback_schemas.setup_config()

    cs = ConfigStore.instance()
    cs.store(
        name="trainer_schema",
        group="tassks/trainer",
        node=TrainerConfig,
    )
