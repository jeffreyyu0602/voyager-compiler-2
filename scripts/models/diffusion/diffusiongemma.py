"""DiffusionGemma-26B-A4B family (``compile_model.py diffusiongemma-26b-a4b``):
block diffusion over Gemma-4 MoE layers, built from its config with random
weights and cut to one sliding-window and one full-attention layer.

Two programs hand state through buffers: ``encode`` (once per prompt)
writes every layer's keys and values of the prompt; ``denoise`` (once per
diffusion step) reads them and the logits of the step before (its
self-conditioning), and writes its own logits back over them.
"""

import torch
from torch import nn
from transformers import (
    AutoConfig,
    DiffusionGemmaForBlockDiffusion,
    DynamicCache,
)

from voyager_compiler import Stage

from ..built import BuiltFamily, seeded, store

# The prompt length; the denoised canvas follows it.
CONTEXT_LENGTH = 1024
LAYER_TYPES = ["sliding_attention", "full_attention"]


def canvas_positions(canvas_length):
    """The positions of a canvas that follows the prompt."""
    return torch.arange(CONTEXT_LENGTH, CONTEXT_LENGTH + canvas_length)[None]


class BlockDiffusion(nn.Module):
    """The model and its programs' state: the prompt's keys and values per
    layer, shaped as the encoder leaves them, and the self-conditioning
    logits.

    Args:
        model: The ``DiffusionGemmaForBlockDiffusion``.
        prompt: The prompt's token ids, which size the caches.
        canvas: A canvas's token ids, which size the logits.
    """

    def __init__(self, model, prompt, canvas):
        super().__init__()
        self.model = model
        text = model.config.get_text_config()
        with torch.no_grad():
            cache = model.model.encoder(
                input_ids=prompt, past_key_values=DynamicCache(config=text)
            ).past_key_values
            logits = model(
                decoder_input_ids=canvas,
                past_key_values=cache,
                decoder_position_ids=canvas_positions(canvas.shape[1]),
            ).logits
        for index, layer in enumerate(cache.layers):
            self.register_buffer(
                f"key_cache_{index}", layer.keys.clone(), False
            )
            self.register_buffer(
                f"value_cache_{index}", layer.values.clone(), False
            )
        self.register_buffer(
            "self_conditioning", logits.to(model.dtype), persistent=False
        )
        self.layers = len(cache.layers)

    def caches(self):
        """Every layer's ``(key, value)`` buffers."""
        return [
            (getattr(self, f"key_cache_{i}"), getattr(self, f"value_cache_{i}"))
            for i in range(self.layers)
        ]


class Encode(nn.Module):
    """The encoder over a prompt, writing every layer's keys and values."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, input_ids):
        model = self.state.model
        cache = DynamicCache(config=model.config.get_text_config())
        model.model.encoder(input_ids=input_ids, past_key_values=cache)
        written = []
        for layer, (key, value) in zip(cache.layers, self.state.caches()):
            written += [store(key, layer.keys), store(value, layer.values)]
        return tuple(written)


class Denoise(nn.Module):
    """One decoder pass over a canvas, attending the prompt's cache and
    conditioned on the step before's logits, which it replaces."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, canvas):
        model = self.state.model
        cache = DynamicCache(config=model.config.get_text_config())
        for layer, (key, value) in zip(cache.layers, self.state.caches()):
            layer.keys, layer.values = key, value
            layer.is_initialized = True
        logits = model(
            decoder_input_ids=canvas,
            self_conditioning_logits=self.state.self_conditioning,
            past_key_values=cache,
            decoder_position_ids=canvas_positions(canvas.shape[1]),
        ).logits
        return store(self.state.self_conditioning, logits)


class DiffusionGemma(BuiltFamily):
    """DiffusionGemma's prompt encoding and one denoising step."""

    CONFIG = "diffusiongemma-26b-a4b"
    stages = ("encode", "denoise")

    def build(self):
        config = AutoConfig.from_pretrained(self.name_or_path)
        text = config.get_text_config()
        text.num_hidden_layers = len(LAYER_TYPES)
        text.layer_types = list(LAYER_TYPES)
        model = DiffusionGemmaForBlockDiffusion._from_config(
            config, dtype=self.dtype
        ).eval()
        generator = seeded()
        prompt = torch.randint(
            0, text.vocab_size, (1, CONTEXT_LENGTH), generator=generator
        )
        canvas = torch.randint(
            0,
            text.vocab_size,
            (1, model.config.canvas_length),
            generator=generator,
        )
        state = BlockDiffusion(model, prompt, canvas)
        return state, {
            "encode": Stage(Encode(state), (prompt,)),
            "denoise": Stage(Denoise(state), (canvas,)),
        }


FAMILY = DiffusionGemma
