from torch import nn, Tensor
from transformers import BatchEncoding

from src.models.adapters import Adapter
from src.models.heads import Head
from src.models.backbones import Backbone


class Model(nn.MOdule):
    pass


class BinaryTestClassificationModel(Model):
    def __init__(
            self,
            backbone: Backbone,
            head: Head,
            adapter: Adapter | None = None
    ) -> None:
        self.backbone = backbone
        self.adapter = adapter
        self.head = head

    def forward(self, encoding: BatchEncoding) -> Tensor:
        output = self.backbone(encoding)
        if self.adapter is not None:
            output = self.adapter(output)
        output = self.head(output)
        return output
