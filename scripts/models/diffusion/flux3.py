"""FLUX 3 klein family (``compile_model.py flux-3-klein``): one step of the
distilled text-to-image sampler, 1024x1024, built from its transformer's
config at the real width with a few blocks of each type.  Attention is
diffusers' own ``scaled_dot_product_attention`` dispatch (the model has no
eager form).

The step is the program the sampler runs once per step: it reads the
image tokens from their buffer, predicts their velocity and writes the
tokens at the step's target time back over the same buffer.
"""

import torch
from diffusers import Flux3Transformer2DModel
from diffusers.modular_pipelines.flux3.before_denoise import (
    Flux3TextRoPEInputsStep,
    _prepare_image_ids,
)
from torch import nn

from voyager_compiler import Stage

from ..built import BuiltFamily, seeded, store

IMAGE_SIZE = 1024
# The VAE downsamples 8x and its latents are packed 2x2 into one token.
PIXELS_PER_TOKEN = 16
LATENT_SIZE = IMAGE_SIZE // PIXELS_PER_TOKEN
LATENT_TOKENS = LATENT_SIZE * LATENT_SIZE
IMAGE_ROPE_SCALE = 0.5
# A prompt padded to the pipeline's multiple of 80 tokens.
TEXT_TOKENS = 240
# Flow times of the distilled sampler's first step and the time it jumps
# to.
FIRST_TIME = 1.0
FIRST_TARGET_TIME = 0.9905
# Reduced depth: one block of each per-mode stack and two joint blocks.
MODE_BLOCKS = 1
JOINT_BLOCKS = 2


class SamplerStep(nn.Module):
    """One step of the distilled sampler over the image-token buffer: the
    velocity at ``time`` moves the tokens to ``target_time``.  The rotary
    position ids are fixed buffers kept in float32.

    Args:
        transformer: The denoiser.
        latents: The image-token buffer, ``[1, tokens, channels]``.
        text_tokens: The prompt's length.
    """

    def __init__(self, transformer, latents, text_tokens):
        super().__init__()
        self.transformer = transformer
        self.register_buffer("latents", latents, persistent=False)
        image_ids = _prepare_image_ids(
            LATENT_SIZE, LATENT_SIZE, IMAGE_ROPE_SCALE
        )
        text_ids = Flux3TextRoPEInputsStep._prepare_text_ids(
            torch.empty(1, text_tokens, 0)
        )
        self.register_buffer("image_ids", image_ids, persistent=False)
        self.register_buffer("text_ids", text_ids, persistent=False)

    def forward(self, time, target_time, prompt_embeds):
        velocity = self.transformer(
            hidden_states=self.latents,
            encoder_hidden_states=prompt_embeds,
            timestep=time,
            target_timestep=target_time,
            img_ids=self.image_ids,
            txt_ids=self.text_ids,
            return_dict=False,
        )[0]
        moved = self.latents + (target_time - time) * velocity
        return store(self.latents, moved)


class Flux3(BuiltFamily):
    """FLUX 3 klein's sampler step over random latents and prompt."""

    CONFIG = "flux-3-klein"
    stages = ("denoise",)

    def build(self):
        config = Flux3Transformer2DModel.load_config(self.name_or_path)
        transformer = Flux3Transformer2DModel.from_config(
            config, num_layers=MODE_BLOCKS, num_single_layers=JOINT_BLOCKS
        )
        transformer.eval().to(self.dtype)
        config = transformer.config
        generator = seeded()

        def noise(*shape):
            return torch.randn(*shape, generator=generator).to(self.dtype)

        step = SamplerStep(
            transformer,
            noise(1, LATENT_TOKENS, config.in_channels),
            TEXT_TOKENS,
        )
        inputs = (
            torch.tensor([FIRST_TIME], dtype=self.dtype),
            torch.tensor([FIRST_TARGET_TIME], dtype=self.dtype),
            noise(1, TEXT_TOKENS, config.joint_attention_dim),
        )
        return step, {"denoise": Stage(step, inputs)}


FAMILY = Flux3
