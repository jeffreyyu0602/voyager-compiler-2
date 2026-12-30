"""FLUX 3 Action family (``compile_model.py flux-3-action``): lerobot's
FLUX 3 Action policy, a world action model, set up as Black Forest Labs'
DROID checkpoint is, with random weights and a few layers of each stack.

One action inference runs three programs, handing state through buffers:
``text`` runs the Qwen3-VL text encoder over the task and over the empty
caption and writes the hidden states of its layers as the two contexts (once
per task); ``vision`` encodes the observed frame, the cameras on one canvas,
with the video VAE, whose attention gives each pixel a window of its own;
``denoise`` (``num_inference_steps`` times) reads them, the observed frame's
latents and the robot state, predicts the velocity of the future video and
of the actions under classifier-free guidance, and writes both one UniPC
step on.
"""

import os
from unittest.mock import patch

import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.flux3.configuration_flux3 import Flux3Config
from lerobot.policies.flux3.f3 import packing, sampling, video_vae, wiring
from lerobot.policies.flux3.f3.positional import (
    batched_prc_audio,
    batched_prc_vid,
    times_to_ids,
)
from lerobot.policies.flux3.f3.runtime import random_init_
from lerobot.policies.flux3.f3.transformer import JointSingleSeqParams
from lerobot.utils.constants import ACTION, OBS_STATE
from torch import nn
from transformers import Qwen3VLConfig, Qwen3VLModel

from voyager_compiler import Stage

from ..built import BuiltFamily, seeded, store
from .unipc import SolverStream, flow_scheduler, solver_weights

# Blocks kept: of the 5 each stream has of its own and of the 28 joint ones.
MODE_BLOCKS = 1
JOINT_BLOCKS = 2
# Blocks kept in the four stages of the video encoder, of 1, 4, 8 and 8.  The
# last two stages have one more each, which halves the frames.
VISION_BLOCKS = [1, 2, 2, 2]
# Layers kept of the text encoder's 36.  The context is eight layers' hidden
# states side by side (4, 8, ... 32): here the kept layers', four times each.
TEXT_LAYERS = 2
CONTEXT_LAYERS = [1] * 4 + [2] * 4
# The text encoder's config, beside the model's.
TEXT_ENCODER_DIR = "text_encoder"
# The DROID checkpoint's setup, from its model card: three cameras on one
# canvas, eight joint and gripper positions, 32 actions at 15 Hz.
CAMERAS = ("wrist", "left", "right")
CAMERA_SHAPE = (3, 360, 640)
CANVAS = (544, 736)
ACTION_DIM = 8
FPS = 15.0
# Tokens of the captions in the chat template, a task of twelve words and the
# empty caption, and the multiple of 80 the policy pads both to.
TASK_TOKENS = 20
EMPTY_TOKENS = 8
CAPTION_LENGTH = 80
# The first special token: text tokens are below it.
FIRST_SPECIAL_TOKEN = 151643
# The padding token of the text encoder's tokenizer.
PAD_TOKEN = 151643
# The captions of the two passes of classifier-free guidance.
CAPTIONS = ("task", "empty")


def droid_config():
    """The policy's config as the DROID checkpoint's model card gives it."""
    cameras = {
        f"observation.images.{name}": PolicyFeature(
            FeatureType.VISUAL, CAMERA_SHAPE
        )
        for name in CAMERAS
    }
    state = PolicyFeature(FeatureType.STATE, (ACTION_DIM,))
    action = PolicyFeature(FeatureType.ACTION, (ACTION_DIM,))
    return Flux3Config(
        input_features={**cameras, OBS_STATE: state},
        output_features={ACTION: action},
        conditioning="frame",
        action_representation="absolute",
        camera_layout="droid",
        canvas_hw=CANVAS,
        gripper_flip_dims=[-1],
        text_fixed_length=None,
        video_position_fps=None,
        fps=FPS,
        device="cpu",
    )


def neighbours(size, window):
    """The ``window`` positions each of ``size`` positions attends: around
    it, moved inward at the ends."""
    first = (torch.arange(size) - window // 2).clamp(0, size - window)
    return first[:, None] + torch.arange(window)


def window_attention(query, key, value, kernel_size, attention_kwargs):
    """NATTEN's ``na2d``: each pixel attends the window around it.

    NATTEN computes it with a CUDA kernel or with ``flex_attention``, which no
    export lowers; here each pixel gathers its window's keys and values.

    Args:
        query, key, value: ``[batch, height, width, heads, head_dim]``.
        kernel_size: Height and width of the window.
        attention_kwargs: NATTEN's choice of a kernel, not used.
    """
    batch, height, width, heads, head_dim = query.shape
    rows, columns = map(neighbours, (height, width), kernel_size)
    window = (rows[:, None, :, None] * width + columns[None, :, None]).reshape(
        height * width, -1
    )
    # One attention a pixel, of one query.
    query = query.reshape(-1, heads, 1, head_dim)
    key, value = (
        x.flatten(1, 2)[:, window].flatten(0, 1).transpose(1, 2)
        for x in (key, value)
    )
    attended = nn.functional.scaled_dot_product_attention(query, key, value)
    return attended.reshape(batch, height, width, heads, head_dim)


class PolicyState(nn.Module):
    """The networks and what the programs hand each other: both captions'
    contexts, the observed frame's latent tokens and the two streams of the
    flow.  Every token's position is fixed by the config.

    Args:
        config: The ``Flux3Config``.
        denoiser: The policy's ``JointSingleSeq``.
        text_encoder: The ``Qwen3VLModel``.
        vision: The video VAE's ``ViTNormInference``.
        generator: Draws the observed frame's latents and the noise.
    """

    def __init__(self, config, denoiser, text_encoder, vision, generator):
        super().__init__()
        self.config = config
        self.denoiser = denoiser
        self.text_encoder = text_encoder
        self.vision = vision
        dtype = denoiser.txt_in.weight.dtype
        packer = packing.build_packer(config)

        def latents(frames):
            shape = (1, packing.LATENT_CHANNELS, frames, *config.latent_hw)
            return torch.randn(shape, generator=generator)

        observed, observed_ids = batched_prc_vid(
            latents(1), torch.zeros(1, 1, dtype=torch.long)
        )
        video, video_ids = batched_prc_vid(
            latents(packer.predicted_latent_frames(config)),
            packer.predicted_video_times(config, 1),
        )
        actions, action_ids = batched_prc_audio(
            torch.randn(1, ACTION_DIM, config.chunk_size, generator=generator),
            times_to_ids(packer.action_times(config, 1)),
        )
        self.register_buffer("observed", observed.to(dtype), False)
        self.video = SolverStream(video)
        self.actions = SolverStream(actions)
        # ``text`` writes these.  Equal ones would leave no guidance to check
        # when a stage runs alone.
        shape = (1, CAPTION_LENGTH, denoiser.txt_in.in_features)
        for caption in CAPTIONS:
            context = torch.randn(shape, generator=generator).to(dtype)
            self.register_buffer(f"{caption}_context", context, False)
        self.register_buffer("observed_ids", observed_ids, False)
        self.register_buffer("video_ids", video_ids, False)
        self.register_buffer("action_ids", action_ids, False)
        self.register_buffer(
            "context_ids", packing.pack_text(context)["ctx_ids"], False
        )


class Text(nn.Module):
    """The text encoder over both captions, writing the contexts."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def context(self, input_ids, attention_mask):
        """One caption's hidden states, the layers side by side (the
        policy's ``forward_bucketed`` behind its tokenizer)."""
        states = self.state.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        ).hidden_states
        layers = [states[index] for index in CONTEXT_LAYERS]
        return torch.stack(layers, dim=2).flatten(2)

    def forward(self, task, empty):
        return tuple(
            store(getattr(self.state, f"{name}_context"), self.context(*inputs))
            for name, inputs in zip(CAPTIONS, (task, empty))
        )


class Vision(nn.Module):
    """The video VAE's encoder over the canvas.

    The policy repeats the frame to a clip of 45 and keeps the first latent
    frame, which the causal encoder makes of the first frame alone."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, canvas):
        state = self.state
        dtype = state.observed.dtype
        # NATTEN, an extension for CUDA, need not be installed then.
        without_natten = patch.multiple(
            video_vae,
            create=True,
            na2d=window_attention,
            _natten_attention_kwargs=lambda *tensors: None,
        )
        with without_natten:
            latents = state.vision.encode(
                canvas.to(dtype), chunked_encode=False
            )
        height, width = state.config.latent_hw
        tokens = latents[..., :height, :width].flatten(2).transpose(1, 2)
        return store(state.observed, tokens)


class Denoise(nn.Module):
    """One UniPC step (one round of the policy's ``_sample``): the velocity
    of both streams at ``timestep`` under classifier-free guidance moves them
    with the step's ``solver_weights``."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, timestep, weights, robot_state):
        state, config = self.state, self.state.config
        dtype = state.observed.dtype
        flow = {
            "x_video": state.video.sample.to(dtype),
            "x_action": state.actions.sample.to(dtype),
        }
        fixed = {
            "x_video_ids": state.video_ids,
            "x_action_ids": state.action_ids,
            "x_video_cond": state.observed,
            "x_video_cond_ids": state.observed_ids,
            "x_video_cond_timesteps": torch.zeros(1, state.observed.shape[1]),
            "x_action_cond": robot_state.to(dtype),
            "x_action_cond_ids": torch.zeros(1, 1, 4, dtype=torch.long),
            "x_action_cond_timesteps": torch.zeros(1, 1),
            "vector": torch.zeros(1, packing.VEC_DIM, dtype=dtype),
        }
        time = timestep / 1000.0
        timesteps = {
            f"{name}_timesteps": time.expand(1, tokens.shape[1])
            for name, tokens in flow.items()
        }
        velocity = sampling.cfg_two_pass(
            state.denoiser,
            flow,
            fixed,
            timesteps,
            (state.empty_context, state.context_ids),
            (state.task_context, state.context_ids),
            {
                "x_video": config.guidance_scale,
                "x_action": config.guidance_scale_action,
            },
        )
        return (
            *state.video.advance(velocity["x_video"].float(), weights),
            *state.actions.advance(velocity["x_action"].float(), weights),
        )


class Flux3Action(BuiltFamily):
    """FLUX 3 Action's text, vision and denoising programs over a random
    observation."""

    CONFIG = "flux-3-action"
    stages = ("text", "vision", "denoise")

    def build(self):
        config = droid_config()
        params = wiring.restrict_content_streams(
            JointSingleSeqParams(
                depth=MODE_BLOCKS, depth_single_blocks=JOINT_BLOCKS
            ),
            wiring.REQUIRED_CONTENT_STREAMS,
        )
        denoiser = wiring.build_action_dit(
            wiring.action_dit_params(
                params, config.action_modality, ACTION_DIM
            ),
            modality=config.action_modality,
            dtype=self.dtype,
        )
        text_config = Qwen3VLConfig.from_pretrained(
            os.path.join(self.name_or_path, TEXT_ENCODER_DIR)
        )
        text_config.text_config.num_hidden_layers = TEXT_LAYERS
        # The captions hold no image: the vision tower never runs.
        text_config.vision_config.depth = 0
        text_config.vision_config.deepstack_visual_indexes = []
        text_encoder = Qwen3VLModel._from_config(
            text_config, attn_implementation=self.args.attn_implementation
        )
        text_encoder.eval().to(self.dtype)
        vision = video_vae.ViTNormInference(
            video_vae.ViTNormInferenceParams(enc_depths=VISION_BLOCKS)
        )
        del vision.model.decoder
        random_init_(vision, self.dtype)
        generator = seeded()
        state = PolicyState(config, denoiser, text_encoder, vision, generator)
        cameras = torch.rand(
            len(CAMERAS), 1, *CAMERA_SHAPE, generator=generator
        )
        canvas = packing.compose_canvas(
            cameras, config.camera_layout, config.canvas_hw
        )
        captions = tuple(
            self.caption(tokens, generator)
            for tokens in (TASK_TOKENS, EMPTY_TOKENS)
        )
        scheduler = flow_scheduler(
            config.num_inference_steps, config.sampler_shift
        )
        robot_state = packing.pack_actions(
            torch.randn(1, 1, ACTION_DIM, generator=generator),
            None,
            None,
            config.action_modality,
            scale=config.action_scale,
            targets=False,
        )["x_action_cond"]
        timestep = scheduler.timesteps[0]
        denoise = (timestep, solver_weights(scheduler)[0], robot_state)
        return state, {
            "text": Stage(Text(state), captions),
            "vision": Stage(Vision(state), (canvas[None],)),
            "denoise": Stage(Denoise(state), denoise),
        }

    def caption(self, tokens, generator):
        """A random caption of ``tokens`` tokens, padded, and its mask."""
        input_ids = torch.full((1, CAPTION_LENGTH), PAD_TOKEN)
        input_ids[:, :tokens] = torch.randint(
            0, FIRST_SPECIAL_TOKEN, (1, tokens), generator=generator
        )
        return input_ids, (torch.arange(CAPTION_LENGTH) < tokens).long()[None]


FAMILY = Flux3Action
