from typing import Any, cast

from torch import nn
from transformers import AutoConfig, AutoModel, BatchEncoding, PretrainedConfig
from transformers.modeling_outputs import BaseModelOutputWithPooling

from src.data_modules.transformations import Transformation
from src.utils.io_utils import translate_gcs_dir_to_local


class Backbone(nn.Module):
    def __init__(self, transformation: Transformation) -> None:
        super().__init__()
        self.transformation = transformation

    def get_transformation(self) -> Transformation:
        return self.transformation


class HuggingFaceBackbone(Backbone):
    def __init__(
        self,
        pretrained_model_name_or_path: str,
        transformation: Transformation,
        pretrained: bool = False,
        model_type: str | None = None,
    ) -> None:
        super().__init__(transformation)

        self.backbone = self.get_backbone(
            pretrained_model_name_or_path, pretrained, model_type
        )

    def forward(self, encodings: BatchEncoding) -> BaseModelOutputWithPooling:
        output: BaseModelOutputWithPooling = self.backbone(**encodings)
        return output

    def get_backbone(
        self,
        pretrained_model_name_or_path: str,
        pretrained: bool,
        model_type: str | None,
    ) -> nn.Module:
        path = translate_gcs_dir_to_local(pretrained_model_name_or_path)

        if model_type is None:
            config = AutoConfig.from_pretrained(path)
        else:
            config_dict, _ = PretrainedConfig.get_config_dict(path)
            config_dict.pop("model_type", None)
            config = AutoConfig.for_model(model_type, **config_dict)

        if pretrained:
            backbone: nn.Module = AutoModel.from_pretrained(path, config=config)
        else:
            backbone = cast(nn.Module, cast(Any, AutoModel).from_config(config))
        return backbone
