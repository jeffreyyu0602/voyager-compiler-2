"""Whisper large-v3 family (``compile_model.py whisper-large-v3``): one
30 s window transcribed, built from its config with random weights and cut
to two encoder and two decoder layers.

Three programs run one after another, handing state through buffers:
``encoder`` (once per window) writes the audio's hidden states;
``cross_cache`` (once per window) projects them into every decoder layer's
cross-attention keys and values; ``decode`` (once per text token) reads
those and its static self-attention cache, which it writes the token's
keys and values into.
"""

import torch
from torch import nn
from transformers import WhisperConfig, WhisperForConditionalGeneration
from transformers.cache_utils import (
    DynamicCache,
    DynamicLayer,
    EncoderDecoderCache,
)
from transformers.integrations.executorch import (
    TorchExportableModuleWithStaticCache,
)
from transformers.modeling_outputs import CausalLMOutputWithPast

from voyager_compiler import Stage

from ..built import BuiltFamily, seeded, store

# Layers kept of each stack; every Whisper layer of a stack is alike.
ENCODER_LAYERS = 2
DECODER_LAYERS = 2
# Mel frames of one 30 s window.
WINDOW_FRAMES = 3000
# Start-of-transcript, language, task and no-timestamps: the first
# generated token is written at this cache position.
PROMPT_LENGTH = 4


class Encoder(nn.Module):
    """The audio encoder: one window's log-mel features to the hidden
    states the decoder cross-attends, written into ``states``."""

    def __init__(self, model, states):
        super().__init__()
        self.encoder = model.get_encoder()
        # A buffer of this module too: the graph writes or reads the
        # very tensor the other programs hold.
        self.register_buffer("states", states, persistent=False)

    def forward(self, input_features):
        hidden = self.encoder(input_features).last_hidden_state
        return store(self.states, hidden)


class DecoderLM(nn.Module):
    """Whisper's text decoder as a causal LM over a fixed cross-attention
    cache: every layer's cross keys and values are buffers
    (``cross_key_cache_<i>``, ``cross_value_cache_<i>``) that
    ``CrossCache`` writes once per window; a decoder step reads them and
    never the encoder output.  ``forward`` takes the arguments a static
    KV-cache wrapper passes a causal LM."""

    def __init__(self, model):
        super().__init__()
        self.decoder = model.get_decoder()
        self.proj_out = model.proj_out
        self.config = model.config
        self.generation_config = model.generation_config
        config = model.config
        heads = config.decoder_attention_heads
        shape = (1, heads, config.max_source_positions, config.d_model // heads)
        self.cross_cache = DynamicCache(config=config)
        self.cross_cache.layers = []
        for index in range(config.decoder_layers):
            layer = DynamicLayer()
            for kind in ("key", "value"):
                name = f"cross_{kind}_cache_{index}"
                self.register_buffer(
                    name, torch.zeros(shape, dtype=model.dtype), False
                )
                setattr(layer, f"{kind}s", self.get_buffer(name))
            layer.is_initialized = True
            self.cross_cache.layers.append(layer)

    @property
    def device(self):
        return self.proj_out.weight.device

    @property
    def dtype(self):
        return self.proj_out.weight.dtype

    def forward(
        self,
        input_ids,
        attention_mask=None,
        past_key_values=None,
        use_cache=True,
        cache_position=None,
        **unused,
    ):
        cache = EncoderDecoderCache(past_key_values, self.cross_cache)
        # The decoder runs its cross-attention only when given encoder
        # states, and reads none of them once the cross cache is filled:
        # the first cross buffer stands in for them.
        hidden = self.decoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            encoder_hidden_states=self.cross_key_cache_0,
            past_key_values=cache,
            use_cache=use_cache,
            cache_position=cache_position,
        ).last_hidden_state
        return CausalLMOutputWithPast(logits=self.proj_out(hidden[:, -1:]))


class CrossCache(nn.Module):
    """Project the encoder's hidden states into every decoder layer's
    cross-attention keys and values, written into the decoder's buffers."""

    def __init__(self, lm, states):
        super().__init__()
        self.lm = lm
        # A buffer of this module too: the graph writes or reads the
        # very tensor the other programs hold.
        self.register_buffer("states", states, persistent=False)

    def forward(self):
        written = []
        for index, layer in enumerate(self.lm.decoder.layers):
            attention = layer.encoder_attn
            shape = (1, -1, attention.num_heads, attention.head_dim)
            for kind, projection in (
                ("key", attention.k_proj),
                ("value", attention.v_proj),
            ):
                projected = projection(self.states)
                projected = projected.view(shape).transpose(1, 2)
                buffer = self.lm.get_buffer(f"cross_{kind}_cache_{index}")
                written.append(store(buffer, projected))
        return tuple(written)


class Programs(nn.Module):
    """The model and the state its programs hand each other: the encoder
    output, the cross-attention caches and the self-attention cache."""

    def __init__(self, model):
        super().__init__()
        config = model.config
        self.register_buffer(
            "encoder_states",
            torch.zeros(
                1,
                config.max_source_positions,
                config.d_model,
                dtype=model.dtype,
            ),
            persistent=False,
        )
        self.lm = DecoderLM(model)
        self.lm.generation_config.update(
            use_cache=True,
            cache_implementation="static",
            cache_config={
                "batch_size": 1,
                "max_cache_len": config.max_target_positions,
            },
        )
        self.encoder = Encoder(model, self.encoder_states)
        self.cross_cache = CrossCache(self.lm, self.encoder_states)
        self.decode = TorchExportableModuleWithStaticCache(self.lm)


class Whisper(BuiltFamily):
    """Whisper's encoder, cross-attention cache and decode step."""

    CONFIG = "whisper-large-v3"
    stages = ("encoder", "cross_cache", "decode")

    def build(self):
        config = WhisperConfig.from_pretrained(self.name_or_path)
        config.encoder_layers = ENCODER_LAYERS
        config.decoder_layers = DECODER_LAYERS
        model = WhisperForConditionalGeneration._from_config(
            config,
            dtype=self.dtype,
            attn_implementation=self.args.attn_implementation,
        ).eval()
        programs = Programs(model).eval()
        generator = seeded()
        features = torch.randn(
            1, config.num_mel_bins, WINDOW_FRAMES, generator=generator
        ).to(self.dtype)
        tokens = torch.randint(
            0, config.vocab_size, (1, PROMPT_LENGTH + 1), generator=generator
        )
        # The prompt's tokens, decoded one by one, fill the self-attention
        # cache the compiled step reads.
        with torch.no_grad():
            programs.encoder(features)
            programs.cross_cache()
            for position in range(PROMPT_LENGTH):
                programs.decode(
                    input_ids=tokens[:, position : position + 1],
                    cache_position=torch.tensor([position]),
                )
        step = {
            "input_ids": tokens[:, PROMPT_LENGTH:],
            "cache_position": torch.tensor([PROMPT_LENGTH]),
        }
        return programs, {
            "encoder": Stage(programs.encoder, (features,)),
            "cross_cache": Stage(programs.cross_cache),
            "decode": Stage(programs.decode, kwargs=step),
        }


FAMILY = Whisper
