"""Praxis-1 family (``compile_model.py praxis-1``): lerobot's copy of Runway's
Praxis-1, a world action model, built from the DROID checkpoint's config with
random weights, a few layers of each stack kept.

One action inference denoises a window of two chunks, the one the robot has
just executed and the next, in two steps.  It runs four programs, handing
state through buffers: ``text`` encodes the task and the blank caption (once
per task); ``encode`` streams the executed frames through the video VAE and
writes their latents and those of the window's first frame; ``denoise`` runs
the video encoder, a mixture of experts, on both captions, the decoder behind
it and the action expert on its layers' outputs, and writes the video and the
actions one Euler step on; ``act``, the last step, moves the actions alone,
so it runs neither the decoder nor the second caption.
"""

import json
import os
from unittest.mock import patch

import torch
from lerobot.policies.praxis.praxis_core import layers, vae
from lerobot.policies.praxis.praxis_core.action_expert import (
    run_expert_on_taps_k,
)
from lerobot.policies.praxis.praxis_core.model import (
    PraxisModel,
    SamplerSettings,
)
from lerobot.policies.praxis.praxis_core.sampler import (
    guidance_combine,
    window_time_grid,
)
from torch import nn
from transformers import AutoConfig, AutoModel

from voyager_compiler import Stage

from ..built import BuiltFamily, seeded, store

# Layers kept: of the video encoder's 14 and the decoder's 6, one with a
# dense feed-forward and one with the mixture of experts each; of the action
# expert's 16, two that read an encoder layer's output and two that do not.
ENCODER = {"depth": 2, "dense_blocks": [0], "tap_blocks": [0, 1]}
DECODER = {"depth": 2, "dense_blocks": [0]}
EXPERT_LAYERS = 4
# The text encoder's layers built, of 24: the context is the output of the
# third last, so one period of its layers, three with linear attention and
# one with full attention, computes it.
TEXT_LAYERS = 6
TEXT_HIDDEN_STATE = -3
# The text encoder's config, beside the model's.
TEXT_ENCODER_DIR = "text_encoder"
# The picture kept of each camera's 224 x 416 (``--full_size`` keeps it whole).
# The video encoder has 1,031 rows then, a prime: the array takes them padded.
SMALL_VIEW = (96, 288)
# Chunks of the window, the executed one and the next, and the frames of the
# executed one: its first and four for each later latent.
CHUNKS = 2
EXECUTED_FRAMES = 21
FRAMES_PER_LATENT = 4
# Tokens of a task of twelve words and of the blank caption, which the
# policy pads to a multiple of 32 and cuts back behind the text encoder.
TASK_TOKENS = 20
BLANK_TOKENS = 1
PADDED_TOKENS = 32
# The first special token of the tokenizer: text tokens are below it.
FIRST_SPECIAL_TOKEN = 248044
CAPTIONS = ("task", "blank")


class PolicyState(nn.Module):
    """The networks and what the programs hand each other: both captions'
    text states, the latents of the window's first frame and of the executed
    chunk, the window's noisy video and actions, and the attention masks,
    which the window alone decides.

    Args:
        model: The ``PraxisModel``.
        autoencoder: The policy's VAE.
        text_encoder: The text encoder's language model.
        frame_size: Height and width of the camera canvas.
        generator: Draws the noise.
    """

    def __init__(self, model, autoencoder, text_encoder, frame_size, generator):
        super().__init__()
        self.model = model
        self.autoencoder = autoencoder
        self.text_encoder = text_encoder
        height, width = (
            size // stride for size, stride in zip(frame_size, (32, 32))
        )
        channels = model.backbone.encoder.input_projections[
            "VideoTensor"
        ].proj.in_features
        latents = model.config["chunking"]["latents_per_chunk"]
        grid = (height, width)
        for name, tokens in zip(CAPTIONS, (TASK_TOKENS, BLANK_TOKENS)):
            states = torch.zeros(
                1, tokens, text_encoder.config.hidden_size, dtype=model.dtype
            )
            self.register_buffer(f"{name}_states", states, False)
        for name, frames in (("anchor", 1), ("executed", latents)):
            zeros = torch.zeros(1, channels, frames, *grid, dtype=model.dtype)
            self.register_buffer(name, zeros, False)
        noise = torch.randn(
            1, channels, CHUNKS * latents, *grid, generator=generator
        )
        self.register_buffer("video", noise, False)
        width = model.config["action_expert"]["action_patch_dim"]
        noise = torch.randn(CHUNKS * latents, width, generator=generator)
        self.register_buffer("actions", noise, False)
        self.keep_masks()

    def keep_masks(self):
        """Evaluate the attention mask of each sequence length once, as the
        policy keeps its block masks."""

        def attend(query, key, value, block_mask, **_):
            tokens = query.shape[-2]
            if not hasattr(self, f"mask_{tokens}"):
                rows = torch.arange(tokens)
                mask = block_mask.mask_mod(
                    None, None, rows[:, None], rows[None, :]
                )
                self.register_buffer(f"mask_{tokens}", mask, False)
            return query

        with torch.no_grad():
            for name in CAPTIONS:
                self.encode_window(name, torch.ones(()), True, attend)

    def attend(self, query, key, value, scale=None, enable_gqa=False, **_):
        """The backbone's attention.  The policy calls ``flex_attention``,
        whose block masks an export cannot lower; this is its own dense form
        (``set_flex_attention_mode``) on the kept masks."""
        return nn.functional.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=getattr(self, f"mask_{query.shape[-2]}"),
            scale=scale,
            enable_gqa=enable_gqa,
        )

    def encode_window(self, caption, time, decode, attend=None):
        """The video backbone on the window with one caption: the video's
        velocity, if ``decode``, and the encoder layers the expert reads."""
        with patch.object(
            layers, "_compiled_flex_attention", attend or self.attend
        ):
            return self.model.backbone.forward_chunk_causal(
                getattr(self, f"{caption}_states"),
                self.anchor,
                self.executed,
                self.video.to(self.model.dtype),
                time.to(self.model.dtype).expand(1, CHUNKS),
                decode=decode,
            )

    def action_velocity(self, taps, time, proprio):
        """The expert on the encoder's layers: the model's
        ``_action_velocity``, which takes the time as a Python number, a
        constant to an export."""
        return run_expert_on_taps_k(
            self.model.action_expert,
            taps.taps,
            taps.embeddings,
            taps.rope_ids,
            global_spans=taps.global_spans,
            noised_span=taps.noised_span,
            clean_span=taps.clean_span,
            n_chunks=CHUNKS,
            frames_per_chunk=taps.frames_per_chunk,
            tokens_per_frame=taps.tokens_per_frame,
            noised_actions=self.actions[None],
            action_t_per_chunk=time.expand(1, CHUNKS),
            proprio_per_chunk=proprio,
        ).float()[0]

    def encode_frames(self, frames):
        """The policy's latents of a clip of frames scaled to -1 to 1, streamed
        as its VAE does it: the first frame, then four at a time, every causal
        convolution keeping its last two frames for the next.  The VAE's own
        loop (``encode_eager``) computes in float16, which no target has."""
        encoder, project = self.autoencoder.encoder, self.autoencoder.conv1
        pixels = vae.patchify(frames)
        caches = vae.Caches(vae.count_causal_convs(encoder))
        latents = []
        first, rest = pixels[:, :, :1], pixels[:, :, 1:]
        for piece in (first, *rest.split(FRAMES_PER_LATENT, dim=2)):
            if piece.shape[2] == 0:
                continue
            caches.index = 0
            latents.append(project(encoder(piece, caches)).chunk(2, dim=1)[0])
        shape = (1, -1, 1, 1, 1)
        mean, inverse_std = (x.view(shape) for x in self.autoencoder.scale)
        latent = (torch.cat(latents, dim=2) - mean) * inverse_std
        return vae.to_policy_latent(latent)


class Text(nn.Module):
    """The text encoder over both captions."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, task, blank):
        written = []
        for name, (input_ids, attention_mask) in zip(CAPTIONS, (task, blank)):
            states = self.state.text_encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            ).hidden_states[TEXT_HIDDEN_STATE]
            buffer = getattr(self.state, f"{name}_states")
            written.append(store(buffer, states[:, : buffer.shape[1]]))
        return tuple(written)


class Encode(nn.Module):
    """The VAE's encoder over the executed chunk's frames and over the first
    of them alone."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, frames):
        state = self.state
        return (
            store(state.executed, state.encode_frames(frames)),
            store(state.anchor, state.encode_frames(frames[:, :, :1])),
        )


class Denoise(nn.Module):
    """One Euler step of the window's video and actions (one round of
    ``sample_window_joint``), the video under guidance by the caption."""

    def __init__(self, state, guidance_scale):
        super().__init__()
        self.state = state
        self.guidance_scale = guidance_scale

    def forward(self, time, dt, proprio):
        state = self.state
        given = state.encode_window("task", time, True)
        actions = state.action_velocity(given.taps, time, proprio)
        free = state.encode_window("blank", time, True)
        video = guidance_combine(
            given.velocity, free.velocity, self.guidance_scale
        )
        return (
            store(state.video, state.video + dt * video),
            store(state.actions, state.actions + dt * actions),
        )


class Act(nn.Module):
    """The last Euler step, of the actions alone."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, time, dt, proprio):
        state = self.state
        given = state.encode_window("task", time, False)
        velocity = state.action_velocity(given.taps, time, proprio)
        return store(state.actions, state.actions + dt * velocity)


def shrink_views(video):
    """Give the views of config ``video``, side by side on its canvas,
    ``SMALL_VIEW`` each."""
    height, width = SMALL_VIEW
    views = {
        view: [0, height, nth * width, (nth + 1) * width]
        for nth, view in enumerate(video["views"])
    }
    video.update(
        height=height,
        width=len(views) * width,
        tile_height=height,
        tile_width=width,
        tile_bounds_rows_cols=views,
    )


class Praxis1(BuiltFamily):
    """Praxis-1's four programs over a random observation."""

    CONFIG = "praxis-1"
    stages = ("text", "encode", "denoise", "act")

    def build(self):
        with open(os.path.join(self.name_or_path, "config.json")) as file:
            config = json.load(file)
        config["backbone"]["encoder"].update(ENCODER)
        config["backbone"]["decoder"].update(DECODER)
        config["action_expert"]["num_layers"] = EXPERT_LAYERS
        if not self.args.full_size:
            shrink_views(config["video"])
        model = PraxisModel.from_config(config)
        # The compiled flex attention is a kernel of its own; this is the
        # expert's dense form of it.
        model.action_expert.attention = "sdpa"
        text_config = AutoConfig.from_pretrained(
            os.path.join(self.name_or_path, TEXT_ENCODER_DIR)
        ).get_text_config()
        text_config.num_hidden_layers = TEXT_LAYERS
        text_config.layer_types = text_config.layer_types[:TEXT_LAYERS]
        text_encoder = AutoModel.from_config(
            text_config, attn_implementation=self.args.attn_implementation
        )
        autoencoder = vae.Autoencoder()
        del autoencoder.decoder
        if not self.args.full_size:
            # The second residual block of a stage repeats the first.
            for stage in autoencoder.encoder.downsamples:
                del stage.downsamples[1]
        generator = seeded()
        for tower in (model.backbone.encoder, model.backbone.decoder):
            tower.t_embedding.freqs.normal_(generator=generator)
            tower.t_embedding.phases.uniform_(generator=generator)
        for parameter in (*model.parameters(), *autoencoder.parameters()):
            # Praxis builds its networks for a checkpoint, uninitialized.
            parameter.data.normal_(std=0.02, generator=generator)
        for network in (model, autoencoder, text_encoder):
            network.eval().to(self.dtype)
        video = config["video"]
        size = (video["height"], video["width"])
        state = PolicyState(model, autoencoder, text_encoder, size, generator)
        captions = tuple(
            self.caption(tokens, generator)
            for tokens in (TASK_TOKENS, BLANK_TOKENS)
        )
        frames = torch.randint(
            0, 256, (1, 3, EXECUTED_FRAMES, *size), generator=generator
        )
        # Scaling the cameras' frames is the host's, ahead of the program.
        frames = autoencoder._to_unit(frames.float()).to(self.dtype)
        proprio = torch.randn(
            1,
            CHUNKS,
            config["action_expert"]["proprio_patch_dim"],
            generator=generator,
        )
        settings = SamplerSettings()
        first, last, end = window_time_grid(
            settings.num_steps, settings.t_shift
        )
        denoise = (torch.tensor(first), torch.tensor(last - first), proprio)
        act = (torch.tensor(last), torch.tensor(end - last), proprio)
        scale = settings.cfg_video_scale
        return state, {
            "text": Stage(Text(state), captions),
            "encode": Stage(Encode(state), (frames,)),
            "denoise": Stage(Denoise(state, scale), denoise),
            "act": Stage(Act(state), act),
        }

    def caption(self, tokens, generator):
        """A random caption of ``tokens`` tokens, padded, and its mask."""
        input_ids = torch.zeros(1, PADDED_TOKENS, dtype=torch.long)
        input_ids[:, :tokens] = torch.randint(
            0, FIRST_SPECIAL_TOKEN, (1, tokens), generator=generator
        )
        return input_ids, (torch.arange(PADDED_TOKENS) < tokens).long()[None]


FAMILY = Praxis1
