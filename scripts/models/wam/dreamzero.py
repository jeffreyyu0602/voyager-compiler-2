"""DreamZero family (``compile_model.py dreamzero``): the world action model
of NVIDIA's GEAR lab, from its own code (``dreamzero0/dreamzero``), built from
the DROID checkpoint's config with random weights and two layers of each
transformer.

The policy predicts a chunk of video and actions at a time, block after
block, with a cache of every earlier block's keys and values: what it saw,
not what it predicted.  One action inference runs these programs, handing
state through buffers: ``text`` encodes the task and the negative prompt
(once per task); ``image`` encodes the first frame of the cache's window with
CLIP and the video VAE (once per window of chunks); ``encode`` encodes
the frames seen since the last chunk; ``cache`` runs the transformer on their
latents for both prompts and appends their keys and values; ``denoise`` reads
the caches, predicts the velocity of the next video and actions under
classifier-free guidance and writes both one UniPC step on; ``reuse`` makes
such a step with the last velocity.  Of the sixteen steps eight are
``denoise``.  The caches are the last chunk's of a window, the fullest.
"""

import json
import math
import os
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from voyager_compiler import Stage

from ..built import BuiltFamily, seeded, store
from .unipc import SolverStream, flow_scheduler, solver_weights

# DreamZero's switch for its own export: rotary embeddings in real numbers and
# torch's attention.  Its modules read it when they are imported and built.
EXPORT_SWITCH = {"ENABLE_TENSORRT": "true"}
with patch.dict(os.environ, EXPORT_SWITCH):
    from groot.vla.model.dreamzero.modules import wan2_1_submodule
    from groot.vla.model.dreamzero.modules.wan_video_dit_action_casual_chunk import (  # noqa: E501
        CausalWanModel,
    )
    from groot.vla.model.dreamzero.modules.wan_video_image_encoder import (
        WanImageEncoder,
    )
    from groot.vla.model.dreamzero.modules.wan_video_text_encoder import (
        WanTextEncoder,
    )
    from groot.vla.model.dreamzero.modules.wan_video_vae import VideoVAE_

# Layers kept: the transformer's of 40, the text encoder's of 24.  The image
# encoder leaves its last layer out, so three of its 32 run two.
LAYERS = 2
IMAGE_LAYERS = 3
# The camera canvas, two by two views of 176 x 320, and its latents: the VAE
# downsamples eight times, and the transformer reads them in 2 x 2 patches.
CANVAS = (352, 640)
# What is kept of it, of the chunks of a window and of the residual blocks in
# each stage of the VAE's encoder (``--full_size`` keeps all).
SMALL_CANVAS = (96, 160)
SMALL_CHUNKS = 2
SMALL_RESIDUAL_BLOCKS = 1
RESIDUAL_BLOCKS = 2
VAE_STRIDE = 8
PATCH = 2
LATENT_CHANNELS = 16
# The latents' mean and standard deviation, channel by channel
# (``WanVideoVAE``, which builds them on a GPU).
# fmt: off
LATENT_MEAN = (
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
    0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
)
LATENT_STD = (
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
    3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
)
# fmt: on
# Frames per latent frame of the VAE.
FRAMES_PER_LATENT = 4
# The solver's steps, their shift and the guidance scale
# (``WANPolicyHead.__init__``).
SOLVER_STEPS = 16
SOLVER_SHIFT = 5.0
GUIDANCE_SCALE = 5.0
# The image encoder's output: 257 tokens of 1280 channels.
IMAGE_TOKENS = (257, 1280)
# Text tokens: a task of twelve words, and the negative prompt's.
PROMPT_TOKENS = (20, 126)
VOCABULARY = 256384
BRANCHES = ("prompt", "negative")


def attend(query, key, value, k_lens=None):
    """Torch's attention in place of the cross-attention's flash attention,
    which only a GPU runs; no prompt masks its padding (``k_lens``)."""
    heads_first = (x.transpose(1, 2) for x in (query, key, value))
    return nn.functional.scaled_dot_product_attention(*heads_first).transpose(
        1, 2
    )


class Normalize(nn.Module):
    """torchvision's ``Normalize`` without its check that no deviation is
    zero, which reads values an export cannot know."""

    def __init__(self, transform):
        super().__init__()
        self.mean = transform.mean
        self.std = transform.std

    def forward(self, image):
        shape = (-1, 1, 1)
        mean = image.new_tensor(self.mean).view(shape)
        return (image - mean) / image.new_tensor(self.std).view(shape)


class PolicyState(nn.Module):
    """The networks and what the programs hand each other: both prompts'
    text states, the first frame's image tokens and latents, the seen
    frames' latents, every layer's keys and values for both prompts, the two
    streams of the flow and their last velocities.

    Args:
        model: The ``CausalWanModel``.
        text_encoder: The ``WanTextEncoder``.
        image_encoder: The ``WanImageEncoder``.
        autoencoder: The ``VideoVAE_``, without its decoder.
        canvas: Height and width of the camera canvas.
        frames: Latent frames of a window of chunks.
        horizon: Actions of a chunk.
        generator: Draws the noise.
    """

    def __init__(
        self,
        model,
        text_encoder,
        image_encoder,
        autoencoder,
        canvas,
        frames,
        horizon,
        generator,
    ):
        super().__init__()
        self.model = model
        self.text_encoder = text_encoder
        self.image_encoder = image_encoder
        self.autoencoder = autoencoder
        self.block = model.num_frame_per_block
        # At the window's last chunk: all but the frames that it has just seen
        # and those that it predicts.
        self.cached_frames = frames - 2 * self.block
        self.canvas = canvas
        self.grid = tuple(size // VAE_STRIDE for size in canvas)
        dtype = model.patch_embedding.weight.dtype

        def state(name, *shape):
            self.register_buffer(name, torch.zeros(1, *shape, dtype=dtype))

        for branch in BRANCHES:
            state(f"{branch}_states", model.text_len, model.text_dim)
        state("image_tokens", *IMAGE_TOKENS)
        # The first frame's latents behind a mask that marks it.
        channels = LATENT_CHANNELS + FRAMES_PER_LATENT
        state("first_frame", channels, frames, *self.grid)
        state("seen", LATENT_CHANNELS, self.block, *self.grid)
        heads = (model.num_heads, model.dim // model.num_heads)
        tokens = (frames - self.block) * model.frame_seqlen
        for branch in BRANCHES:
            for layer in range(LAYERS):
                cache = torch.zeros(2, 1, tokens, *heads, dtype=dtype)
                self.register_buffer(f"{branch}_cache_{layer}", cache, False)
        shapes = {
            "video": (1, LATENT_CHANNELS, self.block, *self.grid),
            "actions": (1, horizon, model.action_dim),
        }
        for name, shape in shapes.items():
            noise = torch.randn(shape, generator=generator).to(dtype)
            setattr(self, name, SolverStream(noise))
            velocity = torch.zeros_like(noise)
            self.register_buffer(f"{name}_velocity", velocity, False)

    def caches(self, branch):
        return [
            getattr(self, f"{branch}_cache_{layer}") for layer in range(LAYERS)
        ]

    def encode_frames(self, frames):
        """The normalized latents of a clip."""
        scale = [torch.tensor(LATENT_MEAN), 1.0 / torch.tensor(LATENT_STD)]
        return self.autoencoder.encode(frames, scale)

    def predict(self, branch, latents, timestep, start, caches, **actions):
        """The transformer on latent frames ``start`` and after, given one
        prompt and ``caches``.

        It puts the size of its patch grid into a tensor and reads it back,
        values an export cannot know: both readers get the same numbers."""
        model = self.model
        frames = latents.shape[2]
        grid = np.array((frames, *(size // PATCH for size in self.grid)))
        frequencies, unpatchify = model._create_freqs, model.unpatchify
        with (
            patch.object(
                model,
                "_create_freqs",
                lambda grid_size, start_frame: frequencies(grid, start_frame),
            ),
            patch.object(
                model, "unpatchify", lambda x, grid_size: unpatchify(x, grid)
            ),
            patch.object(wan2_1_submodule, "flash_attention", attend),
        ):
            return model._forward_inference(
                latents,
                timestep.expand(1, frames),
                context=getattr(self, f"{branch}_states"),
                seq_len=frames * model.frame_seqlen,
                kv_cache=caches,
                crossattn_cache=None,
                current_start_frame=start,
                y=self.first_frame[:, :, start : start + frames],
                clip_feature=self.image_tokens,
                **actions,
            )


class Text(nn.Module):
    """The text encoder over both prompts, its padding set to zero."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, prompt, negative):
        written = []
        for branch, (ids, mask) in zip(BRANCHES, (prompt, negative)):
            states = self.state.text_encoder(ids, mask)
            buffer = getattr(self.state, f"{branch}_states")
            written.append(store(buffer, states * mask[..., None]))
        return tuple(written)


class Image(nn.Module):
    """The window's first frame: its image tokens, and the VAE's latents of
    a clip that is empty but for it (the policy's ``encode_image``)."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, frame):
        state = self.state
        tokens = state.image_encoder.encode_image(frame.transpose(1, 2))
        later = (state.first_frame.shape[2] - 1) * FRAMES_PER_LATENT
        empty = frame.new_zeros(1, 3, later, *state.canvas)
        clip = torch.cat((frame, empty), dim=2)
        latents = state.encode_frames(clip)
        mask = torch.zeros_like(latents[:, :FRAMES_PER_LATENT])
        mask[:, :, :1] = 1
        return (
            store(state.image_tokens, tokens),
            store(state.first_frame, torch.cat((mask, latents), dim=1)),
        )


class Encode(nn.Module):
    """The VAE's encoder over the frames seen since the last chunk."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, frames):
        latents = self.state.encode_frames(frames)
        return store(self.state.seen, latents[:, :, -self.state.block :])


class Cache(nn.Module):
    """The transformer on the seen frames' latents, without noise: their
    keys and values, appended to both prompts' caches."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self):
        state = self.state
        cached = state.cached_frames * state.model.frame_seqlen
        written = []
        for branch in BRANCHES:
            caches = state.caches(branch)
            _, _, longer = state.predict(
                branch,
                state.seen,
                torch.zeros(1, 1, dtype=torch.long),
                state.cached_frames,
                [cache[:, :, :cached] for cache in caches],
            )
            for cache, values in zip(caches, longer):
                written.append(
                    store(cache[:, :, cached:], values[:, :, cached:])
                )
        return tuple(written)


class Denoise(nn.Module):
    """One step of the flow with a new velocity: the video's under guidance
    by the prompt, the actions' of the prompt alone."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, timestep, weights, robot_state):
        state = self.state
        start = state.cached_frames + state.block
        horizon = state.actions.sample.shape[1]
        given, free = (
            state.predict(
                branch,
                state.video.sample,
                timestep,
                start,
                state.caches(branch),
                action=state.actions.sample,
                timestep_action=timestep.expand(1, horizon),
                state=robot_state,
            )
            for branch in BRANCHES
        )
        video = free[0] + GUIDANCE_SCALE * (given[0] - free[0])
        return (
            store(state.video_velocity, video),
            store(state.actions_velocity, given[1]),
            *state.video.advance(video, weights),
            *state.actions.advance(given[1], weights),
        )


class Reuse(nn.Module):
    """One step of the flow with the last velocity."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, weights):
        state = self.state
        return (
            *state.video.advance(state.video_velocity, weights),
            *state.actions.advance(state.actions_velocity, weights),
        )


class DreamZero(BuiltFamily):
    """DreamZero's programs over a random observation."""

    CONFIG = "dreamzero"
    stages = ("text", "image", "encode", "cache", "denoise", "reuse")

    def build(self):
        with open(os.path.join(self.name_or_path, "config.json")) as file:
            head = json.load(file)["action_head_cfg"]["config"]
        settings = {
            name: value
            for name, value in head["diffusion_model_cfg"].items()
            if not name.startswith("_")
        }
        settings["num_layers"] = LAYERS
        canvas, residual_blocks = CANVAS, RESIDUAL_BLOCKS
        frames = 1 + (head["num_frames"] - 1) // FRAMES_PER_LATENT
        if not self.args.full_size:
            canvas, residual_blocks = SMALL_CANVAS, SMALL_RESIDUAL_BLOCKS
            frames = 1 + SMALL_CHUNKS * settings["num_frame_per_block"]
        patch_size = VAE_STRIDE * PATCH
        settings["frame_seqlen"] = math.prod(canvas) // patch_size**2
        with patch.dict(os.environ, EXPORT_SWITCH):
            model = CausalWanModel(**settings)
        # Zero as built, which would leave the video's velocity zero.
        nn.init.normal_(model.head.head.weight, std=0.02)
        text_encoder = WanTextEncoder(num_layers=LAYERS)
        image_encoder = WanImageEncoder()
        visual = image_encoder.model.visual
        visual.transformer = visual.transformer[:IMAGE_LAYERS]
        image_encoder.model.textual = None
        transforms = image_encoder.transforms.transforms
        transforms[-1] = Normalize(transforms[-1])
        autoencoder = VideoVAE_(
            z_dim=LATENT_CHANNELS, num_res_blocks=residual_blocks
        )
        del autoencoder.decoder
        for network in (model, text_encoder, image_encoder, autoencoder):
            network.eval().to(self.dtype)
        generator = seeded()
        state = PolicyState(
            model,
            text_encoder,
            image_encoder,
            autoencoder,
            canvas,
            frames,
            head["action_horizon"],
            generator,
        )

        def pixels(count):
            shape = (1, 3, count, *canvas)
            return (torch.rand(shape, generator=generator) * 2 - 1).to(
                self.dtype
            )

        prompts = tuple(
            self.prompt(tokens, model.text_len, generator)
            for tokens in PROMPT_TOKENS
        )
        # The frames of the last chunk, behind the first of them again.
        seen = pixels(1 + state.block * FRAMES_PER_LATENT)
        robot_state = torch.randn(
            1, 1, head["max_state_dim"], generator=generator
        ).to(self.dtype)
        scheduler = flow_scheduler(SOLVER_STEPS, SOLVER_SHIFT)
        weights = solver_weights(scheduler)
        return state, {
            "text": Stage(Text(state), prompts),
            "image": Stage(Image(state), (pixels(1),)),
            "encode": Stage(Encode(state), (seen,)),
            "cache": Stage(Cache(state)),
            "denoise": Stage(
                Denoise(state),
                (scheduler.timesteps[0], weights[0], robot_state),
            ),
            "reuse": Stage(Reuse(state), (weights[3],)),
        }

    def prompt(self, tokens, length, generator):
        """A random prompt of ``tokens`` tokens, padded, and its mask."""
        ids = torch.zeros(1, length, dtype=torch.long)
        ids[:, :tokens] = torch.randint(
            1, VOCABULARY, (1, tokens), generator=generator
        )
        return ids, (torch.arange(length) < tokens).long()[None]


FAMILY = DreamZero
