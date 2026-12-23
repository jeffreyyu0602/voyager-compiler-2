"""SAM 3.1 family (``compile_model.py sam3.1``): transformers' ``Sam3Model``
on the default ``Sam3Config`` (standing in for SAM 3.1, whose code and
config are not public), random weights, cut to a few layers of each kind.

One text-prompted image runs four programs, handing state through buffers:
``image_encoder`` (once per image) writes the FPN levels and their
position encodings; ``text_encoder`` (once per prompt) writes the projected
prompt; ``detector`` reads both; ``detector_box_prompt`` is the detector
given one box prompt besides.
"""

from unittest.mock import patch

import torch
from torch import nn
from transformers import AutoModel, Sam3Config
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.sam3.modeling_sam3 import Sam3VisionEncoderOutput

from voyager_compiler import Stage

from ..built import BuiltFamily, seeded, store

# Tokens of the prompt that hold text; the rest of the context is padding.
PROMPT_TOKENS = 4
# FPN levels the detector's coordinate grids read: the coarsest it uses
# is level ``DETECTOR_LEVELS - 1`` of the vision model's levels.
DETECTOR_LEVELS = 3
# One positive box in normalized (cx, cy, w, h).
BOX_PROMPT = [[[0.5, 0.5, 0.3, 0.4]]]
# Reduced depth: the ViT keeps one windowed and one global layer; the
# decoder keeps two layers so a layer reads boxes refined by the previous.
VISION_LAYERS = 2
VISION_GLOBAL_LAYERS = [1]
TEXT_LAYERS = 1
GEOMETRY_LAYERS = 1
DETR_ENCODER_LAYERS = 1
DETR_DECODER_LAYERS = 2


def reduced_config():
    """The default ``Sam3Config`` at reduced depth."""
    config = Sam3Config()
    backbone = config.vision_config.backbone_config
    backbone.num_hidden_layers = VISION_LAYERS
    backbone.global_attn_indexes = list(VISION_GLOBAL_LAYERS)
    config.text_config.num_hidden_layers = TEXT_LAYERS
    config.geometry_encoder_config.num_layers = GEOMETRY_LAYERS
    config.detr_encoder_config.num_layers = DETR_ENCODER_LAYERS
    config.detr_decoder_config.num_layers = DETR_DECODER_LAYERS
    return config


class Sam3State(nn.Module):
    """The model and what its encoders hand the detector: every FPN level
    and its position encoding, and the projected prompt, as buffers shaped
    as the encoders leave them."""

    def __init__(self, model, image, input_ids, attention_mask):
        super().__init__()
        self.model = model
        with torch.no_grad():
            vision = model.vision_encoder(image)
            text = model.get_text_features(
                input_ids=input_ids, attention_mask=attention_mask
            ).pooler_output
        self.levels = len(vision.fpn_hidden_states)
        for index in range(self.levels):
            self.register_buffer(
                f"fpn_{index}", vision.fpn_hidden_states[index].clone(), False
            )
            self.register_buffer(
                f"fpn_position_{index}",
                vision.fpn_position_encoding[index].clone(),
                False,
            )
        self.register_buffer("text_features", text.clone(), False)

    def fpn(self, kind):
        return [getattr(self, f"{kind}_{i}") for i in range(self.levels)]


class ImageEncoder(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, image):
        output = self.state.model.vision_encoder(image)
        written = []
        for buffer, value in zip(
            self.state.fpn("fpn"), output.fpn_hidden_states
        ):
            written.append(store(buffer, value))
        for buffer, value in zip(
            self.state.fpn("fpn_position"), output.fpn_position_encoding
        ):
            written.append(store(buffer, value))
        return tuple(written)


class TextEncoder(nn.Module):
    """The CLIP text encoder with the projection to the detector width."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, input_ids, attention_mask):
        features = self.state.model.get_text_features(
            input_ids=input_ids, attention_mask=attention_mask
        ).pooler_output
        return store(self.state.text_features, features)


class Detector(nn.Module):
    """Everything after the two encoders: the geometry encoder when boxes
    are given, the fusion encoder, the query decoder and the mask decoder.

    The query decoder builds ``arange(height)`` from a tensor holding the
    fused map's height, which exports as a data-dependent length; its
    coordinate grids are built from the map's static shape instead (same
    values).
    """

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, attention_mask, input_boxes=None):
        model = self.state.model
        fpn = self.state.fpn("fpn")
        positions = self.state.fpn("fpn_position")
        decoder = model.detr_decoder
        height, width = fpn[DETECTOR_LEVELS - 1].shape[-2:]

        def static_coords(unused_height, unused_width, dtype, device):
            rows = torch.arange(0, height, device=device, dtype=dtype)
            columns = torch.arange(0, width, device=device, dtype=dtype)
            return rows / height, columns / width

        with patch.object(decoder, "_get_coords", static_coords):
            output = model(
                vision_embeds=Sam3VisionEncoderOutput(
                    fpn_hidden_states=fpn, fpn_position_encoding=positions
                ),
                text_embeds=BaseModelOutputWithPooling(
                    pooler_output=self.state.text_features
                ),
                attention_mask=attention_mask,
                input_boxes=input_boxes,
            )
        return (
            output.pred_masks,
            output.pred_boxes,
            output.pred_logits,
            output.presence_logits,
            output.semantic_seg,
        )


class Sam3(BuiltFamily):
    """SAM 3's encoders and detector over one image and prompt."""

    # Built from the default config: no committed one.
    CONFIG = None
    stages = (
        "image_encoder",
        "text_encoder",
        "detector",
        "detector_box_prompt",
    )

    def build(self):
        model = AutoModel.from_config(
            reduced_config(),
            attn_implementation=self.args.attn_implementation,
        )
        model.eval().to(self.dtype)
        config = model.config
        generator = seeded()
        size = config.vision_config.backbone_config.image_size
        image = torch.randn(1, 3, size, size, generator=generator)
        image = image.to(self.dtype)
        context = config.text_config.max_position_embeddings
        input_ids = torch.randint(
            1, config.text_config.vocab_size, (1, context), generator=generator
        )
        attention_mask = torch.zeros(1, context, dtype=torch.long)
        attention_mask[:, :PROMPT_TOKENS] = 1
        state = Sam3State(model, image, input_ids, attention_mask)
        detector = Detector(state)
        boxes = torch.tensor(BOX_PROMPT, dtype=self.dtype)
        return state, {
            "image_encoder": Stage(ImageEncoder(state), (image,)),
            "text_encoder": Stage(
                TextEncoder(state), (input_ids, attention_mask)
            ),
            "detector": Stage(detector, (attention_mask,)),
            "detector_box_prompt": Stage(detector, (attention_mask, boxes)),
        }


FAMILY = Sam3
