from abc import abstractmethod
from collections.abc import Callable, Iterable, Sequence
from typing import Any

from lightning.pytorch import LightningModule
from lightning.pytorch.utilities.types import LRSchedulerConfig
from torch import Tensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau

from src.data_modules.transformations import Transformation
from src.models.models import Model
from src.training.loss_function import LossFunction
from src.training.schedulers import LightningScheduler
from src.utils.utils import get_logger

ParticularOptimizerType = Callable[
    [Iterable[Tensor] | dict[str, Iterable[Tensor]]], Optimizer
]


class TrainingLightningModule(LightningModule):
    def __init__(
        self,
        model: Model,
        loss: LossFunction,
        optimizer: ParticularOptimizerType,
        scheduler: LightningScheduler | None,
    ) -> None:
        super().__init__()

        self.model = model
        self.loss = loss
        self.partial_optimizer = optimizer
        self.scheduler = scheduler

        self.logging_logger = get_logger(self.__class__.__name__)

    def configure_optimizers(
        self,
    ) -> (
        Optimizer
        | tuple[
            Sequence[Optimizer],
            Sequence[LRScheduler | ReduceLROnPlateau | LRSchedulerConfig],
        ]
    ):
        optimizer = self.partial_optimizer(self.parameters())

        if self.scheduler is not None:
            scheduler = self.scheduler.configure_scheduler(
                optimizer=optimizer,
                estimated_stepping_batches=self.trainer.estimated_stepping_batches,
            )
            return [optimizer], [scheduler]
        return optimizer

    @abstractmethod
    def training_step(self, batch: Any, batch_indes: int) -> Tensor:
        ...  # fmt: skip

    @abstractmethod
    def validation_step(self, batch: Any, batch_ind: int) -> Tensor:
        ...  # fmt: skip

    @abstractmethod
    def get_transformation(self) -> Transformation:
        ...  # fmt: skip
