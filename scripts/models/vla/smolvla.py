"""SmolVLA family (``compile_model.py smolvla``): lerobot's SmolVLA policy
built from its config with random weights (the SmolVLM2 backbone's config
and processor committed beside it) and cut to two layers of each stack.

One action inference runs three programs, handing state through buffers:
``vision`` encodes every camera's image into its tokens; ``prefix`` runs
the language model over the image, language and state tokens and writes
the prefix's padding mask and every layer's keys and values; ``denoise``
(``num_steps`` times) reads them and the noisy action chunk, and writes
the chunk one Euler step on.
"""

import os
from unittest.mock import patch

import torch
from lerobot.configs import PreTrainedConfig
from lerobot.policies.common.vla_utils import make_att_2d_masks, pad_vector
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from torch import nn
from transformers import DynamicCache

from voyager_compiler import Stage
from voyager_compiler.cli_args import model_dtype

from ..built import BuiltFamily, seeded, store

# Layers kept: SigLIP of 12, language model of the 16 the checkpoint keeps
# (of SmolLM2's 32), action expert as many as the language model. Two
# expert layers keep one self-attention and one cross-attention layer.
VISION_LAYERS = 2
LANGUAGE_LAYERS = 2
# Tokens of the padded task that hold text.
TASK_TOKENS = 12
# The backbone's config and processor, beside the policy's config.
VLM_DIR = "vlm"


class PolicyState(nn.Module):
    """The policy's model and what its programs hand each other: every
    camera's image tokens, the prefix's padding mask, every layer's keys
    and values, and the action chunk, shaped as one eager pass leaves
    them.

    Args:
        model: The policy's ``VLAFlowMatching``.
        observation: ``images``, ``lang_tokens``, ``lang_masks``,
            ``state`` and ``noise``, as the programs take them.
    """

    def __init__(self, model, observation):
        super().__init__()
        self.model = model
        self.cameras = len(observation["images"])
        with torch.no_grad():
            tokens = [
                model.vlm_with_expert.embed_image(image)
                for image in observation["images"]
            ]
            pad_masks, keys, values = self.prefix_cache(
                tokens,
                observation["lang_tokens"],
                observation["lang_masks"],
                observation["state"].float(),
            )
        for index, value in enumerate(tokens):
            self.register_buffer(f"image_tokens_{index}", value.clone(), False)
        self.register_buffer("prefix_pad_masks", pad_masks.clone(), False)
        self.layers = len(keys)
        for index, (key, value) in enumerate(zip(keys, values)):
            self.register_buffer(f"key_cache_{index}", key.clone(), False)
            self.register_buffer(f"value_cache_{index}", value.clone(), False)
        self.register_buffer("actions", observation["noise"].clone(), False)

    def image_tokens(self):
        return [getattr(self, f"image_tokens_{i}") for i in range(self.cameras)]

    def caches(self):
        return [
            (getattr(self, f"key_cache_{i}"), getattr(self, f"value_cache_{i}"))
            for i in range(self.layers)
        ]

    def prefix_cache(self, image_tokens, lang_tokens, lang_masks, state):
        """The language model over the prefix: its padding mask and every
        layer's keys and values."""
        model = self.model
        present = [
            torch.ones(tokens.shape[0], dtype=torch.bool)
            for tokens in image_tokens
        ]
        # ``embed_prefix`` encodes the images itself; the prefix starts
        # from the vision program's tokens, so the encoder passes them on.
        with patch.object(
            model.vlm_with_expert, "embed_image", lambda tokens: tokens
        ):
            embeddings, pad_masks, att_masks = model.embed_prefix(
                image_tokens, present, lang_tokens, lang_masks, state=state
            )
        _, cache = model.vlm_with_expert.forward(
            attention_mask=make_att_2d_masks(pad_masks, att_masks),
            position_ids=torch.cumsum(pad_masks, dim=1) - 1,
            past_key_values=None,
            inputs_embeds=[embeddings, None],
            use_cache=True,
        )
        keys = [layer.keys for layer in cache.layers]
        values = [layer.values for layer in cache.layers]
        return pad_masks, keys, values


class Vision(nn.Module):
    """The vision encoder and connector: every camera's image to its
    tokens."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, *images):
        embed = self.state.model.vlm_with_expert.embed_image
        return tuple(
            store(buffer, embed(image))
            for buffer, image in zip(self.state.image_tokens(), images)
        )


class Prefix(nn.Module):
    """The language model over the prefix, writing what the denoising
    steps read."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, lang_tokens, lang_masks, robot_state):
        pad_masks, keys, values = self.state.prefix_cache(
            self.state.image_tokens(),
            lang_tokens,
            lang_masks,
            robot_state.float(),
        )
        written = [store(self.state.prefix_pad_masks, pad_masks)]
        for (key_buffer, value_buffer), key, value in zip(
            self.state.caches(), keys, values
        ):
            written += [store(key_buffer, key), store(value_buffer, value)]
        return tuple(written)


class Denoise(nn.Module):
    """One Euler step of the action expert: the chunk's velocity at
    ``timestep``, given the prefix cache, moves it by ``dt``."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, timestep, dt):
        cache = DynamicCache()
        for index, (key, value) in enumerate(self.state.caches()):
            cache.update(key, value, index)
        velocity = self.state.model.denoise_step(
            prefix_pad_masks=self.state.prefix_pad_masks,
            past_key_values=cache,
            x_t=self.state.actions.float(),
            timestep=timestep,
        )
        return store(self.state.actions, self.state.actions + dt * velocity)


class SmolVla(BuiltFamily):
    """SmolVLA's vision, prefix and denoising programs over a random
    observation."""

    CONFIG = "smolvla"
    stages = ("vision", "prefix", "denoise")

    def build(self):
        path = self.name_or_path
        config = PreTrainedConfig.from_pretrained(path)
        config.device = "cpu"
        config.load_vlm_weights = False
        config.vlm_model_name = os.path.join(path, VLM_DIR)
        config.num_vlm_layers = LANGUAGE_LAYERS
        policy = SmolVLAPolicy(config).eval()
        backbones = policy.model.vlm_with_expert
        # lerobot builds the backbone from its config, which takes no
        # attention setting; Hugging Face's vision tower dispatches on it.
        # The language model and the action expert run lerobot's own eager
        # attention whatever it says.
        backbones.vlm.set_attn_implementation(self.args.attn_implementation)
        vision = backbones.get_vlm_model().vision_model.encoder
        vision.layers = vision.layers[:VISION_LAYERS]
        # The backbones alone have weights in the compile's dtype: in
        # lerobot's code the state, action and time projections read float32.
        # With ``--remove_fp32_casts`` they compute in the compile's dtype
        # too.
        backbones.to(model_dtype(self.args))
        vocab_size = backbones.config.text_config.vocab_size
        observation = self.observation(config, vocab_size)
        state = PolicyState(policy.model, observation)
        timestep = torch.full((1,), 1.0, dtype=torch.float32)
        dt = torch.tensor(-1.0 / config.num_steps, dtype=torch.float32)
        prefix = (
            observation["lang_tokens"],
            observation["lang_masks"],
            observation["state"],
        )
        return state, {
            "vision": Stage(Vision(state), tuple(observation["images"])),
            "prefix": Stage(Prefix(state), prefix),
            "denoise": Stage(Denoise(state), (timestep, dt)),
        }

    def observation(self, config, vocab_size):
        """A random observation at the checkpoint's shapes: one image per
        camera, the padded task of tokens below ``vocab_size``, the padded
        robot state and the noise.  Its floats are in the compile's dtype."""
        generator = seeded()
        width, height = config.resize_imgs_with_padding
        images = [
            torch.rand(1, 3, height, width, generator=generator) * 2.0 - 1.0
            for _ in config.image_features
        ]
        lang_tokens = torch.randint(
            0, vocab_size, (1, config.tokenizer_max_length), generator=generator
        )
        lang_masks = torch.zeros(
            1, config.tokenizer_max_length, dtype=torch.bool
        )
        lang_masks[:, :TASK_TOKENS] = True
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


FAMILY = SmolVla
