"""Xiaomi-Robotics-0 family (``compile_model.py xiaomi-robotics``): the
pre-trained MiBoT policy (``XiaomiRobotics/Xiaomi-Robotics-0-Pretrain``)
built from its config and Hugging Face remote code (committed beside the
config) with random weights, cut to two layers of each stack: the Qwen3-VL
vision tower, its language model and the DiT action head.

One action inference runs three programs, handing state through buffers:
``vision`` encodes both cameras' images into their image tokens and the
deepstack features; ``prefix`` runs the language model over the prompt with
the image tokens placed in it and writes what the action head reads: the
keys and values of the layers it attends, its attention mask, its rotary
tables and the projected robot state; ``denoise`` (``NUM_STEPS`` times)
reads them and the action chunk and writes the chunk one Euler step on.

The remote code targets transformers 4.57; the family runs it on the
project's transformers 5 by three shims that change no computation: the
default rotary initialization transformers 5 dropped from its table is put
back (its own Qwen3-VL formula), the language model's tied weights are
named in transformers 5's form, and the causal mask is built through
transformers 5's signature.
"""

import inspect
from unittest.mock import patch

import torch
from torch import nn
from transformers import AutoConfig, masking_utils
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLTextRotaryEmbedding,
)

from voyager_compiler import Stage

from ..built import BuiltFamily, seeded, store

# Layers kept: the vision tower's of 24, the language model's of 36 and the
# action head's of 16.  The action head attends the last of the language
# model's layers, one each.
VISION_LAYERS = 2
LANGUAGE_LAYERS = 2
ACTION_LAYERS = 2
# The vision layers whose features the deepstack adds to the language
# model's first layers (the checkpoint's are 5, 11 and 17).
DEEPSTACK_LAYERS = [0]
# Cameras and their resolution: the base and left-wrist views at 224 x 224,
# as the checkpoint's deployment example sends them.
CAMERAS = 2
IMAGE_SIZE = 224
# Prompt tokens before the first view, between views and after the last.
PROMPT_TOKENS = 16
VIEW_GAP_TOKENS = 6
TASK_TOKENS = 24
# Euler steps of one action chunk (``MiBoTForActionGeneration.forward``).
NUM_STEPS = 5
# transformers 5's name of the language model head's tied weight.
TIED_WEIGHTS = {"lm_head.weight": "model.language_model.embed_tokens.weight"}


def _causal_mask(
    config,
    input_embeds,
    attention_mask,
    cache_position,
    past_key_values,
    position_ids,
):
    """transformers 4.57's ``create_causal_mask`` call made through
    transformers 5's signature, which derives the positions from
    ``position_ids``; ``cache_position`` is taken for the old signature
    only."""
    return masking_utils.create_causal_mask(
        config=config,
        inputs_embeds=input_embeds,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        position_ids=position_ids,
    )


def load_policy(path, dtype, attn_implementation):
    """The MiBoT policy from the config and remote code in ``path``, random
    weights, cut to the kept layers, in eval mode, and its remote module.

    Args:
        path: The committed config folder.
        dtype: The model's dtype.
        attn_implementation: The vision tower's and language model's
            attention.
    """
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    vision = config.vlm_config.vision_config
    vision.depth = VISION_LAYERS
    vision.deepstack_visual_indexes = list(DEEPSTACK_LAYERS)
    config.vlm_config.text_config.num_hidden_layers = LANGUAGE_LAYERS
    config.dit_config.num_hidden_layers = ACTION_LAYERS
    # The policy takes no attention setting of its own, and the backbone's
    # cannot change once built: the vision tower and language model are
    # built with it.  The action head calls sdpa itself whatever it says.
    for backbone in (config.vlm_config, vision, config.vlm_config.text_config):
        backbone._attn_implementation = attn_implementation
    policy_class = get_class_from_dynamic_module(
        "modeling_mibot.MiBoTForActionGeneration", path
    )
    remote = inspect.getmodule(policy_class)
    default_rope = Qwen3VLTextRotaryEmbedding.compute_default_rope_parameters
    with (
        patch.dict(ROPE_INIT_FUNCTIONS, default=default_rope),
        patch.object(
            remote.Qwen3VLForConditionalGeneration,
            "_tied_weights_keys",
            TIED_WEIGHTS,
        ),
    ):
        policy = policy_class._from_config(config, dtype=dtype)
    return policy.eval(), remote


class PolicyState(nn.Module):
    """The policy and what its programs hand each other, shaped as one
    eager pass leaves them: the image tokens and deepstack features, the
    attended layers' keys and values, the action head's attention mask and
    rotary tables, the projected robot state and the action chunk.

    Args:
        policy: The ``MiBoTForActionGeneration``.
        remote: Its remote code module.
        observation: ``pixel_values``, ``image_grid_thw``, ``input_ids``,
            ``attention_mask``, ``position_ids``, ``state`` and ``noise``.
    """

    def __init__(self, policy, remote, observation):
        super().__init__()
        self.policy = policy
        self.remote = remote
        self.grid = observation["image_grid_thw"].tolist()
        with torch.no_grad():
            embeds, deepstack = self.encode_images(observation["pixel_values"])
            self.register_buffer("image_embeds", embeds.clone(), False)
            self.deepstack_layers = len(deepstack)
            for index, features in enumerate(deepstack):
                name = f"deepstack_embeds_{index}"
                self.register_buffer(name, features.clone(), False)
            prefix = self.prefix(
                observation["input_ids"],
                observation["attention_mask"],
                observation["position_ids"],
                observation["state"],
            )
        keys, values, mask, cos, sin, state = prefix
        self.layers = len(keys)
        for index, (key, value) in enumerate(zip(keys, values)):
            self.register_buffer(f"key_cache_{index}", key.clone(), False)
            self.register_buffer(f"value_cache_{index}", value.clone(), False)
        self.register_buffer("head_attention_mask", mask.clone(), False)
        self.register_buffer("rope_cos", cos.clone(), False)
        self.register_buffer("rope_sin", sin.clone(), False)
        self.register_buffer("state_embed", state.clone(), False)
        self.register_buffer("actions", observation["noise"].clone(), False)

    def deepstack(self):
        return [
            getattr(self, f"deepstack_embeds_{i}")
            for i in range(self.deepstack_layers)
        ]

    def caches(self):
        return [
            (getattr(self, f"key_cache_{i}"), getattr(self, f"value_cache_{i}"))
            for i in range(self.layers)
        ]

    def encode_images(self, pixel_values):
        """The vision tower over every camera's patches: the image tokens
        and the deepstack features."""
        grid = torch.tensor(self.grid, device=pixel_values.device)
        return self.policy.vlm.model.visual(pixel_values, grid_thw=grid)

    def prefix(self, input_ids, attention_mask, position_ids, robot_state):
        """The language model over the prompt and what the policy computes
        before its Euler steps (``MiBoTForActionGeneration.forward``): the
        attended layers' keys and values, the action head's attention mask
        and rotary tables, and the projected robot state."""
        policy = self.policy
        language = policy.vlm.model
        config = policy.config

        def image_features(image_embeds, unused_grid):
            return (image_embeds,), self.deepstack()

        # The prompt starts from the vision program's tokens, passed where
        # the language model takes the images it encodes itself.
        with (
            patch.object(language, "get_image_features", image_features),
            patch.object(self.remote, "create_causal_mask", _causal_mask),
        ):
            output = language(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                pixel_values=self.image_embeds,
                use_cache=True,
            )
        attended = output.past_key_values.layers[-len(policy.dit.layers) :]
        keys = [layer.keys for layer in attended]
        values = [layer.values for layer in attended]
        queries = config.action_length + config.state_length + 1
        rope_positions = (
            torch.arange(queries, device=input_ids.device).view(1, 1, -1)
            + output.position_ids.max(dim=-1)[0][..., None]
            + 1
        )
        state_embed = policy.state_projector(robot_state)
        cos, sin = policy.rotary_emb(state_embed, rope_positions)
        causal = torch.tril(
            torch.ones((1, queries, queries), device=input_ids.device)
        )
        cache_mask = attention_mask[:, None, :].expand(-1, queries, -1)
        mask = torch.cat([cache_mask, causal], dim=-1)[:, None].bool()
        return keys, values, mask, cos, sin, state_embed


class Vision(nn.Module):
    """The vision tower: every camera's patches to the image tokens and
    deepstack features."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, pixel_values):
        embeds, deepstack = self.state.encode_images(pixel_values)
        written = [store(self.state.image_embeds, embeds)]
        for buffer, features in zip(self.state.deepstack(), deepstack):
            written.append(store(buffer, features))
        return tuple(written)


class Prefix(nn.Module):
    """The language model over the prompt, writing what the denoising
    steps read."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, input_ids, attention_mask, position_ids, robot_state):
        keys, values, mask, cos, sin, state_embed = self.state.prefix(
            input_ids, attention_mask, position_ids, robot_state
        )
        written = []
        for (key_buffer, value_buffer), key, value in zip(
            self.state.caches(), keys, values
        ):
            written += [store(key_buffer, key), store(value_buffer, value)]
        written += [
            store(self.state.head_attention_mask, mask),
            store(self.state.rope_cos, cos),
            store(self.state.rope_sin, sin),
            store(self.state.state_embed, state_embed),
        ]
        return tuple(written)


class Denoise(nn.Module):
    """One Euler step of the action head: the chunk's velocity at
    ``timestep``, given the prefix's cache, moves it by ``dt``."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, timestep, dt, action_mask):
        state = self.state
        velocity = state.policy.dit_forward(
            noisy_action=state.actions,
            t=timestep,
            action_mask=action_mask,
            state_embed=state.state_embed,
            position_embeds=(state.rope_cos, state.rope_sin),
            past_key_values=state.caches(),
            attn_mask=state.head_attention_mask,
        )
        return store(state.actions, state.actions + velocity * dt)


class XiaomiRobotics(BuiltFamily):
    """Xiaomi-Robotics-0's vision, prefix and denoising programs over a
    random observation."""

    CONFIG = "xiaomi-robotics"
    stages = ("vision", "prefix", "denoise")

    def build(self):
        policy, remote = load_policy(
            self.name_or_path, self.dtype, self.args.attn_implementation
        )
        observation = self.observation(policy)
        state = PolicyState(policy, remote, observation)
        config = policy.config
        timestep = torch.zeros(1, 1, 1, dtype=self.dtype)
        dt = torch.tensor(1.0 / NUM_STEPS, dtype=torch.float32)
        action_mask = torch.ones(
            1, config.action_length, config.action_dim, dtype=self.dtype
        )
        prefix = (
            observation["input_ids"],
            observation["attention_mask"],
            observation["position_ids"],
            observation["state"],
        )
        return state, {
            "vision": Stage(Vision(state), (observation["pixel_values"],)),
            "prefix": Stage(Prefix(state), prefix),
            "denoise": Stage(Denoise(state), (timestep, dt, action_mask)),
        }

    def observation(self, policy):
        """A random observation at the deployment's shapes: each camera's
        patches as Qwen3-VL's processor flattens them, the prompt with each
        view's image tokens between its vision markers, its Qwen3-VL
        positions (``get_rope_index``), the robot state and the noise."""
        config = policy.config
        vlm = config.vlm_config
        vision = vlm.vision_config
        generator = seeded()
        side = IMAGE_SIZE // vision.patch_size
        grid = torch.tensor([[1, side, side]] * CAMERAS)
        patch_width = (
            vision.in_channels
            * vision.temporal_patch_size
            * vision.patch_size**2
        )
        pixel_values = torch.rand(
            CAMERAS * side * side, patch_width, generator=generator
        )
        pixel_values = (pixel_values * 2.0 - 1.0).to(self.dtype)
        image_tokens = side * side // vision.spatial_merge_size**2

        def text(length):
            return torch.randint(
                0, vlm.vision_start_token_id, (length,), generator=generator
            ).tolist()

        tokens = text(PROMPT_TOKENS)
        for _ in range(CAMERAS):
            tokens += [vlm.vision_start_token_id]
            tokens += [vlm.image_token_id] * image_tokens
            tokens += [vlm.vision_end_token_id] + text(VIEW_GAP_TOKENS)
        tokens += text(TASK_TOKENS)
        input_ids = torch.tensor([tokens])
        attention_mask = torch.ones_like(input_ids)
        position_ids, _ = policy.vlm.model.get_rope_index(
            input_ids, grid, None, attention_mask=attention_mask
        )
        state = torch.randn(
            1, config.state_length, config.state_dim, generator=generator
        )
        noise = torch.randn(
            1, config.action_length, config.action_dim, generator=generator
        )
        return {
            "pixel_values": pixel_values,
            "image_grid_thw": grid,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "state": state.to(self.dtype),
            "noise": noise.to(self.dtype),
        }


FAMILY = XiaomiRobotics
