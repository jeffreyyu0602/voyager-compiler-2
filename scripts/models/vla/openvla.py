"""OpenVLA family (``compile_model.py openvla-7b``): OpenVLA-7B built from
its config and Hugging Face remote code (Prismatic, committed beside the
config) with random weights, cut to three blocks of each vision tower and
two language-model layers.

OpenVLA predicts an action as one token per action dimension, decoded
greedily.  One action inference runs two programs, handing the KV cache
through buffers: ``prefill`` runs both vision towers (DINOv2 and SigLIP),
the projector and the language model over the image patches and the prompt,
writes every layer's keys and values into the cache and returns the first
action token's logits; ``decode`` (once per further action token) reads the
cache, writes the token's keys and values at its position and returns the
next token's logits.

The remote code targets transformers 4.40 and timm 0.9; the family runs it
on the project's transformers 5 and timm 1 by three shims that change no
computation: timm's version check is passed, the sdpa support transformers
queries before the language model exists is answered for it, and
``tie_weights`` takes transformers 5's keyword argument.
"""

import inspect
from functools import partial
from unittest.mock import patch

import timm
import torch
from torch import nn
from transformers import AutoConfig, StaticCache
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from voyager_compiler import Stage

from ..built import BuiltFamily, seeded

# Blocks kept of each vision tower (DINOv2's 24, SigLIP's 27).  Prismatic
# reads the second-to-last block's patches, so two of the three run.
VISION_BLOCKS = 3
# Layers kept of Llama-2's 32.
LANGUAGE_LAYERS = 2
# The prompt: BOS, the task's tokens, then the empty token
# ``predict_action`` appends after "Out:".
BOS_TOKEN = 1
TASK_TOKENS = 20
EMPTY_TOKEN = 29871
# The dataset whose action statistics size the action.
UNNORM_KEY = "bridge_orig"
# Channels of one camera image: DINOv2's and SigLIP's normalizations of it,
# stacked.
IMAGE_CHANNELS = 6
# The timm release the remote code accepts.
TIMM_VERSION = "0.9.16"


def _tie_language_model(model, **kwargs):
    """Prismatic's ``tie_weights``, passing transformers 5's arguments on."""
    return model.language_model.tie_weights(**kwargs)


def _second_to_last_patches(tower, images):
    """A timm vision tower's patches after its second-to-last block, as
    Prismatic's backbone reads them."""
    return tower.get_intermediate_layers(images, n={len(tower.blocks) - 2})[0]


def load_policy(path, dtype, attn_implementation):
    """OpenVLA from the config and remote code in ``path``, random weights,
    cut to ``VISION_BLOCKS`` and ``LANGUAGE_LAYERS``, in eval mode.

    Args:
        path: The committed config folder.
        dtype: The model's dtype.
        attn_implementation: The language model's attention.
    """
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    config.text_config.num_hidden_layers = LANGUAGE_LAYERS
    policy_class = get_class_from_dynamic_module(
        "modeling_prismatic.OpenVLAForActionPrediction", path
    )
    remote = inspect.getmodule(policy_class)
    with (
        patch.object(timm, "__version__", TIMM_VERSION),
        patch.object(remote.PrismaticPreTrainedModel, "_supports_sdpa", True),
        patch.object(
            remote.PrismaticForConditionalGeneration,
            "tie_weights",
            _tie_language_model,
        ),
    ):
        policy = policy_class._from_config(
            config, dtype=dtype, attn_implementation=attn_implementation
        )
    backbone = policy.vision_backbone
    for tower in (backbone.featurizer, backbone.fused_featurizer):
        tower.blocks = tower.blocks[:VISION_BLOCKS]
        tower.forward = partial(_second_to_last_patches, tower)
    return policy.eval()


class PolicyState(nn.Module):
    """The policy and the KV cache its programs hand each other: every
    layer's keys and values over the prompt and the action tokens after
    it, filled by one eager prefill.  As a causal LM's decode cache
    (``clm.max_cache_len``), it holds a whole number of ``cache_block``
    positions, so the KV tensors stay block-aligned.

    Args:
        policy: The ``OpenVLAForActionPrediction``.
        input_ids: The prompt's tokens.
        pixel_values: The camera image, both towers' normalizations
            stacked.
        decode_steps: The action tokens decoded after the prefill's.
        cache_block: The accelerator's vector lanes.
    """

    def __init__(
        self, policy, input_ids, pixel_values, decode_steps, cache_block
    ):
        super().__init__()
        self.policy = policy
        with torch.no_grad():
            _, keys, values = self.prefill(input_ids, pixel_values)
        self.prefill_length = keys[0].shape[2]
        positions = self.prefill_length + decode_steps
        self.cache_length = -(-positions // cache_block) * cache_block
        self.layers = len(keys)
        for index, (key, value) in enumerate(zip(keys, values)):
            for kind, tensor in (("key", key), ("value", value)):
                batch, heads, _, width = tensor.shape
                cache = tensor.new_zeros(batch, heads, self.cache_length, width)
                self.register_buffer(f"{kind}_cache_{index}", cache, False)
        self.write_prefill(keys, values)

    def caches(self):
        return [
            (getattr(self, f"key_cache_{i}"), getattr(self, f"value_cache_{i}"))
            for i in range(self.layers)
        ]

    def prefill(self, input_ids, pixel_values):
        """Prismatic's multimodal forward: the last position's logits and
        every layer's keys and values."""
        output = self.policy(
            input_ids=input_ids, pixel_values=pixel_values, use_cache=True
        )
        cache = output.past_key_values
        keys = [layer.keys for layer in cache.layers]
        values = [layer.values for layer in cache.layers]
        return output.logits[:, -1:], keys, values

    def write_prefill(self, keys, values):
        """Write the prefill's keys and values at the cache's first
        positions; returns the cache buffers."""
        positions = torch.arange(keys[0].shape[2], device=keys[0].device)
        written = []
        for (key_cache, value_cache), key, value in zip(
            self.caches(), keys, values
        ):
            written.append(key_cache.index_copy_(2, positions, key))
            written.append(value_cache.index_copy_(2, positions, value))
        return written

    def static_cache(self, cache_position):
        """A static cache over the cache buffers, holding the positions
        before ``cache_position``."""
        cache = StaticCache(
            config=self.policy.config.text_config,
            max_cache_len=self.cache_length,
        )
        for layer, (keys, values) in zip(cache.layers, self.caches()):
            layer.lazy_initialization(keys, values)
            layer.keys, layer.values = keys, values
            layer.cumulative_length = cache_position.clone()
        return cache


class Prefill(nn.Module):
    """The vision towers, projector and language model over the prompt,
    writing the KV cache the decode steps read."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, input_ids, pixel_values):
        logits, keys, values = self.state.prefill(input_ids, pixel_values)
        return (logits, *self.state.write_prefill(keys, values))


class Decode(nn.Module):
    """One action token through the language model over the KV cache,
    writing its keys and values at ``cache_position``."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, input_ids, cache_position):
        output = self.state.policy(
            input_ids=input_ids,
            past_key_values=self.state.static_cache(cache_position),
            use_cache=True,
        )
        return output.logits


class OpenVla(BuiltFamily):
    """OpenVLA's prefill and action-token decode step over a random image
    and task."""

    CONFIG = "openvla-7b"
    stages = ("prefill", "decode")

    def build(self):
        policy = load_policy(
            self.name_or_path, self.dtype, self.args.attn_implementation
        )
        config = policy.config
        generator = seeded()
        height, width = config.image_sizes[0], config.image_sizes[0]
        pixel_values = torch.randn(
            1, IMAGE_CHANNELS, height, width, generator=generator
        ).to(self.dtype)
        # Task tokens are ordinary words; the action tokens are the last
        # ``n_action_bins`` of the text vocabulary (``policy.vocab_size``).
        first_action = policy.vocab_size - config.n_action_bins
        task = torch.randint(
            BOS_TOKEN + 1, first_action, (1, TASK_TOKENS), generator=generator
        )
        input_ids = torch.cat(
            [torch.tensor([[BOS_TOKEN]]), task, torch.tensor([[EMPTY_TOKEN]])],
            dim=1,
        )
        decode_steps = policy.get_action_dim(UNNORM_KEY) - 1
        state = PolicyState(
            policy,
            input_ids,
            pixel_values,
            decode_steps,
            self.config.vector_lanes or 1,
        )
        action_token = torch.randint(
            first_action, policy.vocab_size, (1, 1), generator=generator
        )
        position = torch.tensor([state.prefill_length])
        return state, {
            "prefill": Stage(Prefill(state), (input_ids, pixel_values)),
            "decode": Stage(Decode(state), (action_token, position)),
        }


FAMILY = OpenVla
