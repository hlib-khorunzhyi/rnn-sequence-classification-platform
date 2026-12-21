from abc import ABC, abstractmethod
from typing import Literal, Protocol

from lightning.pytorch.utilities.types import LRSchedulerConfig
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau


class PartialSchedulerType(Protocol):
    def __call__(
        self,
        optimizer: Optimizer,
        estimated_stepping_batches: int | float | None = None,  # noqa: PYI041
    ) -> LRScheduler | ReduceLROnPlateau:
        ...  # fmt: skip


class LightningScheduler(ABC):
    def __init__(
        self,
        scheduler: PartialSchedulerType,
        interval: Literal["epoch", "step"] = "epoch",
        frequency: int = 1,
        monitor: str = "val_loss",
        strict: bool = True,
        name: str | None = None,
    ) -> None:
        self.scheduler = scheduler
        self.interval = interval
        self.frequency = frequency
        self.monitor = monitor
        self.strict = strict
        self.name = name

    @abstractmethod
    def configure_scheduler(
        self,
        optimizer: Optimizer,
        estimated_stepping_batches: int | float,  # noqa: PYI041
    ) -> LRSchedulerConfig:
        ...  # fmt: skip


class CommonLightningScheduler(LightningScheduler):
    def configure_scheduler(
        self,
        optimizer: Optimizer,
        estimated_stepping_batches: int | float,  # noqa: PYI041
    ) -> LRSchedulerConfig:
        config: LRSchedulerConfig = LRSchedulerConfig(
            scheduler=self.scheduler(optimizer, estimated_stepping_batches),
            interval=self.interval,
            frequency=self.frequency,
            monitor=self.monitor,
            strict=self.strict,
            name=self.name,
        )

        return config
