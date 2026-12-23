"""SDXL base 1.0 family (``compile_model.py sdxl-base-1.0``): one Euler
denoising step of the UNet under classifier-free guidance, built from its
config at the real widths with fewer resnets and transformer layers per
block.

The step is the program the sampler runs once per timestep: it reads the
latents from their buffer, runs the UNet on the guidance batch of two,
combines the halves and writes the next latents back over the same buffer,
so every step reads the latents the one before it left.
"""

import torch
from diffusers import UNet2DConditionModel
from diffusers.models.attention_processor import AttnProcessor
from torch import nn

from voyager_compiler import Stage

from ..built import BuiltFamily, seeded, store

IMAGE_SIZE = 1024
VAE_SCALE_FACTOR = 8
LATENT_SIZE = IMAGE_SIZE // VAE_SCALE_FACTOR
# Classifier-free guidance runs both halves as one batch.
GUIDANCE_BATCH = 2
GUIDANCE_SCALE = 5.0
TEXT_TOKENS = 77
# First timestep of the 50-step Euler schedule with "leading" spacing, its
# noise level and the next step's.
FIRST_TIMESTEP = 981.0
FIRST_SIGMA = 14.6146
NEXT_SIGMA = 12.9183
# Reduced depth: one resnet per down block (two per up block, so the skip
# concatenations stay) and one transformer layer per attention block.
LAYERS_PER_BLOCK = 1
TRANSFORMER_LAYERS_PER_BLOCK = 1


class EulerStep(nn.Module):
    """One Euler step of the sampler over the latents buffer.

    Args:
        unet: The denoiser.
        latents: The latents buffer, ``[1, channels, size, size]``.
    """

    def __init__(self, unet, latents):
        super().__init__()
        self.unet = unet
        self.register_buffer("latents", latents, persistent=False)

    def forward(
        self,
        timestep,
        sigma,
        next_sigma,
        encoder_hidden_states,
        text_embeds,
        time_ids,
    ):
        scaled = self.latents / (sigma**2 + 1) ** 0.5
        noise = self.unet(
            scaled.repeat(GUIDANCE_BATCH, 1, 1, 1),
            timestep,
            encoder_hidden_states=encoder_hidden_states,
            added_cond_kwargs={
                "text_embeds": text_embeds,
                "time_ids": time_ids,
            },
            return_dict=False,
        )[0]
        unconditional, conditional = noise.chunk(GUIDANCE_BATCH)
        guided = unconditional + GUIDANCE_SCALE * (conditional - unconditional)
        return store(self.latents, self.latents + (next_sigma - sigma) * guided)


class Sdxl(BuiltFamily):
    """SDXL's denoising step over random latents and prompt embeddings."""

    CONFIG = "sdxl-base-1.0"
    stages = ("denoise",)

    def build(self):
        config = UNet2DConditionModel.load_config(self.name_or_path)
        unet = UNet2DConditionModel.from_config(
            config,
            layers_per_block=LAYERS_PER_BLOCK,
            transformer_layers_per_block=TRANSFORMER_LAYERS_PER_BLOCK,
        )
        if self.args.attn_implementation == "eager":
            unet.set_attn_processor(AttnProcessor())
        unet.eval().to(self.dtype)
        config = unet.config
        generator = seeded()

        def noise(*shape):
            return torch.randn(*shape, generator=generator).to(self.dtype)

        pooled_width = (
            config.projection_class_embeddings_input_dim
            - 6 * config.addition_time_embed_dim
        )
        # original size, crop top-left, target size
        size_ids = torch.tensor(
            [[IMAGE_SIZE, IMAGE_SIZE, 0, 0, IMAGE_SIZE, IMAGE_SIZE]],
            dtype=self.dtype,
        )
        step = EulerStep(
            unet, noise(1, config.in_channels, LATENT_SIZE, LATENT_SIZE)
        )
        inputs = (
            torch.tensor(FIRST_TIMESTEP, dtype=self.dtype),
            torch.tensor(FIRST_SIGMA, dtype=self.dtype),
            torch.tensor(NEXT_SIGMA, dtype=self.dtype),
            noise(GUIDANCE_BATCH, TEXT_TOKENS, config.cross_attention_dim),
            noise(GUIDANCE_BATCH, pooled_width),
            size_ids.repeat(GUIDANCE_BATCH, 1),
        )
        return step, {"denoise": Stage(step, inputs)}


FAMILY = Sdxl
