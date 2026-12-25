from abc import abstractmethod

from torch import Tensor, nn
from transformers import BatchEncoding

from src.data_modules.transformations import Transformation
from src.models.adapters import Adapter
from src.models.backbones import Backbone
from src.models.heads import Head


class Model(nn.Module):
    @abstractmethod
    def get_transformation(self) -> Transformation:
        ...  # fmt: skip


class BinaryTextClassificationModel(Model):
    def __init__(
        self, backbone: Backbone, head: Head, adapter: Adapter | None = None
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.adapter = adapter
        self.head = head

    def forward(self, encoding: BatchEncoding) -> Tensor:
        output: Tensor = self.backbone(encoding)
        if self.adapter is not None:
            output = self.adapter(output)
        output = self.head(output)
        return output  # ignore[no-any-return]

    def get_transformation(self) -> Transformation:
        return self.backbone.get_transformation()
