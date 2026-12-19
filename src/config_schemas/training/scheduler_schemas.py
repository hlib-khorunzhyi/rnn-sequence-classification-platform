from dataclasses import dataclass, field

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING


@dataclass
class SchedulerConfig:
    _target_: str = MISSING
    _partial_: bool = True


@dataclass
class ReduceLROnPlateauSchedulerConfig(SchedulerConfig):
    _target_: str = "torch.optim.lr_scheduler.ReduceLROnPlateau"
    node: str = "max"
    factor: float = 0.1
    patience: int = 10
    threshhold: float = 1e-4
    threshhold_model: str = "rel"
    cooldown: int = 0
    min_lr: float = 0
    eps: float = 1e-8
    verbose: bool = False


@dataclass
class LightningSchedulerConfig:
    _target_: str = MISSING
    scheduler: SchedulerConfig = MISSING
    interval: str = "epoch"
    frequency: int = 1
    monitor: str = "validation_f1_score"
    strict: bool = True
    name: str | None = None


@dataclass
class CommonLightningSchedulerConfig(LightningSchedulerConfig):
    _target_: str = "src.training.schedulers.CommonLightningScheduler"


@dataclass
class ReduceLROnPlateaouLightningSchedulerConfig(CommonLightningSchedulerConfig):
    schedueler: SchedulerConfig = field(
        default_factory=lambda: ReduceLROnPlateauSchedulerConfig(patience=5)
    )


def setup_config() -> None:
    cs = ConfigStore.instance()
    cs.store(
        name="reduce_lr_on_plateau_lightning_scheduler_schema",
        group="tasks/lightning_module/scheduler",
        node=ReduceLROnPlateaouLightningSchedulerConfig,
    )
