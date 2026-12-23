"""Nemotron-3.5 ASR streaming 0.6B family (``compile_model.py
nemotron-asr-0.6b``): transformers' cache-aware FastConformer encoder and
RNN-T head, built from its config with random weights and cut to two
conformer layers.

One streaming step encodes one chunk of audio (320 ms at the default
lookahead of 3 encoder frames) into 4 encoder frames, carrying every
layer's state: the attention's sliding window of keys and values and the
causal convolutions' left context.  Each encoder frame then drives the
RNN-T loop: the joint network scores it against the predictor output, and
the LSTM predictor advances once per emitted token.  Five programs, in the
order a stream runs them, hand state through buffers:

- ``encoder_first_chunk``: the stream's first chunk, from no state; it
  writes the encoder state and frames;
- ``encoder_warmup``: the second chunk, whose attention window is still
  filling, reading and writing the state the first left (chunks 3 to 14
  are one graph each, not compiled here);
- ``encoder_step``: every chunk once the window is full, reading and
  writing the full-window state, and writing the chunk's frames;
- ``predictor``: one LSTM step from the last emitted token, reading and
  writing the LSTM state and writing the predictor output;
- ``joint``: the logits of one encoder frame against the predictor output.

Attention is sdpa: transformers' eager attention masks every position of
this model's relative-position term, so sdpa is the unmodified model's
correct path.
"""

import copy

import torch
from torch import nn
from transformers import AutoConfig, Nemotron3_5AsrForRNNT
from transformers.cache_utils import DynamicCache, DynamicSlidingWindowLayer
from transformers.models.nemotron_asr_streaming import (
    modeling_nemotron_asr_streaming as streaming,
)

from voyager_compiler import Stage

from ..built import BuiltFamily, seeded, store

# Conformer layers kept of 24; every layer is alike. Both LSTM layers stay.
ENCODER_LAYERS = 2
# The right attention context in encoder frames: the checkpoint's default.
LOOKAHEAD = 3
# The language prompt of en-US (the processor's prompt dictionary).
PROMPT_ID = 0
ATTENTION = "sdpa"


def conv_names(model):
    """The padding-cache key of every causal convolution of the encoder,
    subsampling stages first, then the conformer layers."""
    config = model.config.encoder_config
    stages = config.subsampling_factor.bit_length() - 1
    names = [f"subsampling.{index}" for index in range(stages)]
    names += [f"conv.{index}" for index in range(config.num_hidden_layers)]
    return names


def encoder_state(model, key_values, padding):
    """The carried state in the encoder's two caches: every layer's keys,
    every layer's values, and the convolutions' context."""
    keys = [layer.keys for layer in key_values.layers]
    values = [layer.values for layer in key_values.layers]
    convs = [padding.layers[name].cache for name in conv_names(model)]
    return keys + values + convs


class StreamState(nn.Module):
    """A buffer per tensor of one encoder state (keys, values and
    convolution contexts, ``encoder_state``'s order), shaped as given."""

    def __init__(self, tensors):
        super().__init__()
        self.count = len(tensors)
        for index, tensor in enumerate(tensors):
            self.register_buffer(f"state_{index}", tensor.clone(), False)

    def tensors(self):
        return [getattr(self, f"state_{i}") for i in range(self.count)]

    def write(self, tensors):
        return [store(b, t) for b, t in zip(self.tensors(), tensors)]


class EncoderChunk(nn.Module):
    """Encode one chunk of a stream into its frames, from the state in
    ``reads`` (None for the stream's first chunk), writing the state it
    leaves into ``writes`` and its frames into ``frames``.

    Args:
        model: The recognizer.
        seen_frames: Encoder frames the stream produced before the chunk.
        padding: A padding cache of a running stream, whose layers say how
            each convolution pads; its tensors are not kept.  None for the
            first chunk.
        reads: The ``StreamState`` the chunk starts from, or None.
        writes: The ``StreamState`` it leaves.
        frames: The buffer of the chunk's encoder frames.
    """

    def __init__(self, model, seen_frames, padding, reads, writes, frames):
        super().__init__()
        self.model = model
        self.seen_frames = seen_frames
        self.conv_layers = {}
        if padding is not None:
            for name in conv_names(model):
                layer = copy.copy(padding.layers[name])
                layer.cache = None
                self.conv_layers[name] = layer
        self.reads = reads
        self.writes = writes
        self.register_buffer("frames", frames, persistent=False)

    def _caches(self):
        """The two caches a later chunk runs on, from ``reads``."""
        config = self.model.config.encoder_config
        tensors = self.reads.tensors()
        layers = config.num_hidden_layers
        keys, values = tensors[:layers], tensors[layers : 2 * layers]
        convs = tensors[2 * layers :]
        key_values = DynamicCache(config=config)
        key_values.layers = []
        for layer_keys, layer_values in zip(keys, values):
            layer = DynamicSlidingWindowLayer(
                sliding_window=config.sliding_window
            )
            layer.keys, layer.values = layer_keys, layer_values
            layer.dtype, layer.device = layer_keys.dtype, layer_keys.device
            layer.cumulative_length = self.seen_frames
            layer.is_initialized = True
            key_values.layers.append(layer)
        padding = streaming.NemotronAsrStreamingEncoderCausalConvPaddingCache()
        for (name, template), context in zip(self.conv_layers.items(), convs):
            layer = copy.copy(template)
            # The cache layer updates its tensor in place: a copy keeps the
            # buffer as the chunk read it.
            layer.cache = context.clone()
            padding.layers[name] = layer
        return key_values, padding

    def forward(self, input_features, prompt_ids):
        key_values, padding = (None, None)
        if self.reads is not None:
            key_values, padding = self._caches()
        outputs = self.model.get_audio_features(
            input_features=input_features,
            prompt_ids=prompt_ids,
            past_key_values=key_values,
            padding_cache=padding,
            num_lookahead_tokens=LOOKAHEAD,
            use_cache=True,
            output_attention_mask=False,
        )
        state = encoder_state(
            self.model, outputs.past_key_values, outputs.padding_cache
        )
        written = self.writes.write(state)
        return (store(self.frames, outputs.pooler_output), *written)


class Predictor(nn.Module):
    """One step of the RNN-T prediction network from the last emitted
    token: reads and writes the LSTM state, writes the predictor output."""

    def __init__(self, model, hidden_state, cell_state, output):
        super().__init__()
        self.decoder = model.decoder
        self.register_buffer("hidden_state", hidden_state, persistent=False)
        self.register_buffer("cell_state", cell_state, persistent=False)
        self.register_buffer("output", output, persistent=False)

    def forward(self, input_ids):
        embeddings = self.decoder.embedding(input_ids)
        output, (hidden_state, cell_state) = self.decoder.lstm(
            embeddings, (self.hidden_state, self.cell_state)
        )
        return (
            store(self.output, self.decoder.decoder_projector(output)),
            store(self.hidden_state, hidden_state),
            store(self.cell_state, cell_state),
        )


class Joint(nn.Module):
    """The RNN-T joint network: the logits of the next symbol, blank
    included, for encoder frame ``frame`` against the predictor output."""

    def __init__(self, model, frames, predictor_output):
        super().__init__()
        self.joint = model.joint
        self.register_buffer("frames", frames, persistent=False)
        self.register_buffer(
            "predictor_output", predictor_output, persistent=False
        )

    def forward(self, frame):
        encoder_frame = self.frames.index_select(1, frame)
        return self.joint(
            decoder_hidden_states=self.predictor_output[:, None, :, :],
            encoder_hidden_states=encoder_frame[:, :, None, :],
        ).squeeze(2)


class Recognizer(nn.Module):
    """The recognizer and its programs' state."""

    def __init__(self, model):
        super().__init__()
        self.model = model


class NemotronAsr(BuiltFamily):
    """The streaming encoder's chunks and the RNN-T loop's two programs."""

    CONFIG = "nemotron-asr-0.6b"
    stages = (
        "encoder_first_chunk",
        "encoder_warmup",
        "encoder_step",
        "predictor",
        "joint",
    )

    def build(self):
        config = AutoConfig.from_pretrained(self.name_or_path)
        config.encoder_config.num_hidden_layers = ENCODER_LAYERS
        model = Nemotron3_5AsrForRNNT._from_config(
            config, dtype=self.dtype, attn_implementation=ATTENTION
        ).eval()
        holder = Recognizer(model)
        (first, warmup, step), frames = self.stream(model)
        # The first chunk's state is what the second reads; the full
        # window's state is what every later chunk reads and writes.
        holder.after_first = StreamState(warmup[1])
        holder.after_warmup = StreamState(warmup[4])
        holder.full_window = StreamState(step[1])
        holder.register_buffer("frames", frames, persistent=False)
        prompt_ids = torch.tensor([PROMPT_ID])
        programs = {
            "encoder_first_chunk": Stage(
                EncoderChunk(
                    model, 0, None, None, holder.after_first, holder.frames
                ),
                (first[0], prompt_ids),
            ),
            "encoder_warmup": Stage(
                EncoderChunk(
                    model,
                    warmup[2],
                    warmup[3],
                    holder.after_first,
                    holder.after_warmup,
                    holder.frames,
                ),
                (warmup[0], prompt_ids),
            ),
            "encoder_step": Stage(
                EncoderChunk(
                    model,
                    step[2],
                    step[3],
                    holder.full_window,
                    holder.full_window,
                    holder.frames,
                ),
                (step[0], prompt_ids),
            ),
        }
        hidden = config.decoder_hidden_size
        lstm_state = torch.zeros(
            config.num_decoder_layers, 1, hidden, dtype=self.dtype
        )
        output = torch.zeros(1, 1, hidden, dtype=self.dtype)
        holder.register_buffer("predictor_output", output, persistent=False)
        holder.predictor = Predictor(
            model, lstm_state.clone(), lstm_state.clone(), output
        )
        holder.joint = Joint(model, holder.frames, holder.predictor_output)
        token = torch.tensor([[config.blank_token_id]])
        programs.update(
            {
                "predictor": Stage(holder.predictor, (token,)),
                "joint": Stage(holder.joint, (torch.tensor([0]),)),
            }
        )
        return holder, programs

    def stream(self, model):
        """Run a random-feature stream eagerly until the attention window
        is full.

        Returns:
            ``(chunks, frames)``: for the first chunk, the second and the
            first with a full window, ``(features, state it starts from,
            frames seen before it, padding cache before it, state it
            leaves)`` -- the first chunk starts from no state and no
            padding cache -- and the first chunk's encoder frames.
        """
        encoder = model.config.encoder_config
        factor = encoder.subsampling_factor
        window = encoder.sliding_window - 1
        prompt_ids = torch.tensor([PROMPT_ID])
        generator = seeded()

        def features(frames):
            shape = (1, frames, encoder.num_mel_bins)
            return torch.randn(shape, generator=generator).to(self.dtype)

        chunk = features(1 + factor * LOOKAHEAD)
        key_values = padding = state = None
        seen = 0
        chunks = []
        frames = None
        with torch.no_grad():
            while len(chunks) < 3:
                before = (chunk, state, seen, copy.copy(padding))
                outputs = model.get_audio_features(
                    input_features=chunk,
                    prompt_ids=prompt_ids,
                    past_key_values=key_values,
                    padding_cache=padding,
                    num_lookahead_tokens=LOOKAHEAD,
                    use_cache=True,
                    output_attention_mask=False,
                )
                key_values = outputs.past_key_values
                padding = outputs.padding_cache
                state = [
                    t.clone() for t in encoder_state(model, key_values, padding)
                ]
                if frames is None:
                    frames = outputs.pooler_output.clone()
                if len(chunks) < 2 or seen >= window:
                    chunks.append((*before, state))
                seen += outputs.pooler_output.shape[1]
                chunk = features(factor * (LOOKAHEAD + 1))
        return chunks, frames


FAMILY = NemotronAsr
