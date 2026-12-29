"""pi0 family (``compile_model.py pi0``): lerobot's pi0 policy built from
the ``lerobot/pi0_base`` config with random weights, its PaliGemma
backbone (SigLIP and Gemma 2B) and Gemma 300M action expert cut to two
layers each.

One action inference runs three programs, handing state through buffers:
``vision`` encodes every camera's image into its tokens, as one batch;
``prefix`` runs the language model over the image and language tokens and
writes the prefix's padding mask and every layer's keys and values;
``denoise`` (``num_inference_steps`` times) reads them, the robot state and
the noisy action chunk, and writes the chunk one Euler step on.
"""

from unittest.mock import patch

import torch
from lerobot.configs import PreTrainedConfig
from lerobot.policies.common.vla_utils import (
    make_att_2d_masks,
    pad_vector,
    prepare_attention_masks_4d,
)
from lerobot.policies.pi0 import modeling_pi0
from lerobot.policies.pi_gemma import PiGemmaRMSNorm
from torch import nn
from transformers import DynamicCache

from voyager_compiler import Stage
from voyager_compiler.cli_args import model_dtype

from ..built import BuiltFamily, seeded, store

# Layers kept: SigLIP of 27, the language model and the action expert of
# 18 each.  The expert's layer ``i`` reads the language model's layer ``i``
# keys and values, so the two keep as many.
VISION_LAYERS = 2
LANGUAGE_LAYERS = 2
# Tokens of the padded prompt that hold text (of ``tokenizer_max_length``).
PROMPT_TOKENS = 12


def cut_gemma_config(get_gemma_config):
    """``get_gemma_config`` with every variant cut to ``LANGUAGE_LAYERS``."""

    def cut(variant):
        config = get_gemma_config(variant)
        config.depth = LANGUAGE_LAYERS
        return config

    return cut


class PolicyState(nn.Module):
    """The policy's model and what its programs hand each other: every
    camera's image tokens, the prefix's padding mask, every layer's keys
    and values, and the action chunk, shaped as one eager pass leaves
    them.

    Args:
        model: The policy's ``PI0Pytorch`` (or ``PI05Pytorch``).
        observation: ``images``, ``lang_tokens``, ``lang_masks`` and
            ``noise``, as the programs take them.
    """

    def __init__(self, model, observation):
        super().__init__()
        self.model = model
        self.cameras = len(observation["images"])
        with torch.no_grad():
            tokens = self.embed_images(observation["images"])
            pad_masks, keys, values = self.prefix_cache(
                tokens, observation["lang_tokens"], observation["lang_masks"]
            )
        self.register_buffer("image_tokens", tokens.clone(), False)
        self.register_buffer("prefix_pad_masks", pad_masks.clone(), False)
        self.layers = len(keys)
        for index, (key, value) in enumerate(zip(keys, values)):
            self.register_buffer(f"key_cache_{index}", key.clone(), False)
            self.register_buffer(f"value_cache_{index}", value.clone(), False)
        self.register_buffer("actions", observation["noise"].clone(), False)

    def caches(self):
        return [
            (getattr(self, f"key_cache_{i}"), getattr(self, f"value_cache_{i}"))
            for i in range(self.layers)
        ]

    def embed_images(self, images):
        """SigLIP and the projector over every camera's image as one batch,
        as the policy's inference runs them."""
        embed = self.model.paligemma_with_expert.embed_image
        return embed(torch.cat(images, dim=0))

    def prefix_cache(self, image_tokens, lang_tokens, lang_masks):
        """The language model over the prefix: its padding mask and every
        layer's keys and values."""
        model = self.model
        cameras = list(image_tokens.chunk(self.cameras, dim=0))
        present = [
            torch.ones(tokens.shape[0], dtype=torch.bool) for tokens in cameras
        ]
        # ``embed_prefix`` encodes the images itself; the prefix starts
        # from the vision program's tokens, so the encoder passes them on.
        with patch.object(model, "_embed_images", lambda images, *_: images):
            embeddings, pad_masks, att_masks = model.embed_prefix(
                cameras, present, lang_tokens, lang_masks
            )
        masks = prepare_attention_masks_4d(
            make_att_2d_masks(pad_masks, att_masks)
        )
        _, cache = model.paligemma_with_expert.forward(
            attention_mask=masks,
            position_ids=torch.cumsum(pad_masks, dim=1) - 1,
            past_key_values=None,
            inputs_embeds=[embeddings, None],
            use_cache=True,
        )
        keys = [layer.keys for layer in cache.layers]
        values = [layer.values for layer in cache.layers]
        return pad_masks, keys, values

    def prefix_kv_cache(self):
        """The prefix's keys and values as the action expert reads them."""
        cache = DynamicCache()
        for index, (key, value) in enumerate(self.caches()):
            cache.update(key, value, index)
        return cache


class Vision(nn.Module):
    """SigLIP and the projector: every camera's image to its tokens."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, *images):
        tokens = self.state.embed_images(images)
        return store(self.state.image_tokens, tokens)


class Prefix(nn.Module):
    """The language model over the prefix, writing what the denoising
    steps read."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, lang_tokens, lang_masks):
        pad_masks, keys, values = self.state.prefix_cache(
            self.state.image_tokens, lang_tokens, lang_masks
        )
        written = [store(self.state.prefix_pad_masks, pad_masks)]
        for (key_buffer, value_buffer), key, value in zip(
            self.state.caches(), keys, values
        ):
            written += [store(key_buffer, key), store(value_buffer, value)]
        return tuple(written)


class Denoise(nn.Module):
    """One Euler step of the action expert: the chunk's velocity at
    ``timestep``, given the prefix cache and the robot state, moves it by
    ``dt``."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, robot_state, timestep, dt):
        velocity = self.state.model.denoise_step(
            state=robot_state.float(),
            prefix_pad_masks=self.state.prefix_pad_masks,
            past_key_values=self.state.prefix_kv_cache(),
            x_t=self.state.actions.float(),
            timestep=timestep,
        )
        return store(self.state.actions, self.state.actions + dt * velocity)


class Pi0(BuiltFamily):
    """pi0's vision, prefix and denoising programs over a random
    observation."""

    CONFIG = "pi0"
    stages = ("vision", "prefix", "denoise")
    # The lerobot module that builds the policy, and its policy class.
    MODELING = modeling_pi0
    POLICY = modeling_pi0.PI0Policy
    # Tokens of the padded prompt that hold text.
    PROMPT_TOKENS = PROMPT_TOKENS

    def build(self):
        config = PreTrainedConfig.from_pretrained(self.name_or_path)
        config.device = "cpu"
        get_gemma_config = self.MODELING.get_gemma_config
        with patch.object(
            self.MODELING,
            "get_gemma_config",
            cut_gemma_config(get_gemma_config),
        ):
            policy = self.POLICY(config).eval()
        backbones = policy.model.paligemma_with_expert
        vision = backbones.paligemma.model.vision_tower.encoder
        vision.layers = vision.layers[:VISION_LAYERS]
        backbones.paligemma.config.vision_config.num_hidden_layers = (
            VISION_LAYERS
        )
        # The vision tower dispatches on the attention setting; the language
        # model and the action expert run eager attention, as the policy's
        # inference sets them.
        backbones.paligemma.set_attn_implementation(
            self.args.attn_implementation
        )
        language = backbones.paligemma.model.language_model
        language.config._attn_implementation = "eager"
        backbones.gemma_expert.model.config._attn_implementation = "eager"
        # The backbones alone have weights in the compile's dtype: in
        # lerobot's code the state, action and time projections read float32,
        # and so do the adaptive norms' conditioning layers (pi0.5).  With
        # ``--remove_fp32_casts`` they compute in the compile's dtype too.
        backbones.to(model_dtype(self.args))
        for module in backbones.modules():
            if isinstance(module, PiGemmaRMSNorm) and module.dense is not None:
                module.dense.float()
        observation = self.observation(config, language.config.vocab_size)
        state = PolicyState(policy.model, observation)
        return state, self.stages_of(state, config, observation)

    def stages_of(self, state, config, observation):
        """The programs by name, on the observation's inputs."""
        timestep = torch.full((1,), 1.0, dtype=torch.float32)
        dt = torch.tensor(-1.0 / config.num_inference_steps)
        prefix = (observation["lang_tokens"], observation["lang_masks"])
        return {
            "vision": Stage(Vision(state), tuple(observation["images"])),
            "prefix": Stage(Prefix(state), prefix),
            "denoise": Stage(
                Denoise(state), (observation["state"], timestep, dt)
            ),
        }

    def observation(self, config, vocab_size):
        """A random observation at the checkpoint's shapes: one image per
        camera in [-1, 1], the padded prompt of tokens below
        ``vocab_size``, the padded robot state and the noise.  Its floats are
        in the compile's dtype."""
        generator = seeded()
        height, width = config.image_resolution
        images = [
            torch.rand(1, 3, height, width, generator=generator) * 2.0 - 1.0
            for _ in config.image_features
        ]
        length = config.tokenizer_max_length
        lang_tokens = torch.randint(
            0, vocab_size, (1, length), generator=generator
        )
        lang_masks = torch.zeros(1, length, dtype=torch.bool)
        lang_masks[:, : self.PROMPT_TOKENS] = True
        robot = config.robot_state_feature.shape[0]
        state = pad_vector(
            torch.randn(1, robot, generator=generator), config.max_state_dim
        )
        noise = torch.randn(
            1, config.chunk_size, config.max_action_dim, generator=generator
        )
        return {
            "images": [image.to(self.dtype) for image in images],
            "lang_tokens": lang_tokens,
            "lang_masks": lang_masks,
            "state": state.to(self.dtype),
            "noise": noise.to(self.dtype),
        }


FAMILY = Pi0
