"""ConvNeXt-V2 Large family (``compile_model.py convnextv2-large``): one
image classification, built from its config at the real widths with fewer
blocks per stage."""

import torch
from transformers import AutoConfig, ConvNextV2ForImageClassification

from voyager_compiler import Stage

from ..built import BuiltFamily, seeded
from .image import IMAGE_SHAPE

# Blocks per stage: one in each stage, two in the third, so both a block
# following a downsampler and a block following a block are present.
REDUCED_DEPTHS = [1, 1, 2, 1]


class ConvNextV2(BuiltFamily):
    """ConvNeXt-V2 Large over one random ImageNet-shaped image."""

    CONFIG = "convnextv2-large"
    stages = ("inference",)

    def build(self):
        config = AutoConfig.from_pretrained(self.name_or_path)
        config.depths = list(REDUCED_DEPTHS)
        model = ConvNextV2ForImageClassification(config).eval()
        model.to(self.dtype)
        image = torch.randn(IMAGE_SHAPE, generator=seeded()).to(self.dtype)
        return model, {"inference": Stage(model, (image,))}


FAMILY = ConvNextV2
