"""Cosmos 3 Nano family (``compile_model.py cosmos3-nano``): lerobot's
Cosmos 3 policy, a world action model, built from the ``lerobot/Cosmos3-Nano``
config (the DROID recipe) with random weights, its mixture of transformers
cut to two layers.

Each layer has two pathways that meet in one attention: the understanding
pathway reads the prompt, the generation pathway the latents of the video
clip and the actions.  One action inference runs three programs, handing
state through buffers: ``encode`` encodes the observed frame with the video
VAE and writes it, and the robot state, over the noise of the clip's first
latent frame and of the first action; ``prefix`` runs the understanding
pathway over the prompt and over the negative prompt and writes every
layer's keys and values; ``denoise`` (``num_inference_steps`` times) reads
them, predicts the velocity of the future video and of the actions under
classifier-free guidance, and writes both one UniPC step on.

Two parts of the policy are on no action's way: the prompt holds no image,
so the vision tower never runs, and the VAE's decoder only shows the
predicted video.
"""

from unittest.mock import patch

import torch
import torch.nn.functional as F
from lerobot.configs import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.lerobot_types import TransitionKey
from lerobot.policies.common.vla_utils import pad_vector
from lerobot.policies.cosmos3 import modeling_cosmos3
from lerobot.policies.cosmos3.modeling_cosmos3 import (
    Cosmos3NanoPolicy,
    FlowState,
    MoTAttention,
    SequencePlan,
)
from lerobot.policies.cosmos3.processor_cosmos3 import (
    Cosmos3VideoCanvasProcessorStep,
)
from lerobot.utils.constants import ACTION, OBS_STATE
from torch import nn

from voyager_compiler import Stage

from ..built import BuiltFamily, seeded, store
from .unipc import SolverStream, solver_weights

# Layers kept of the mixture of transformers' 36.
LAYERS = 2
# The robot the released config is for, DROID's Franka arm: its cameras in
# the order of the canvas, their size, its frame rate and the width of its
# state and actions.
CAMERAS = ("wrist_left", "exterior_1_left", "exterior_2_left")
VIEW_SIZE = (360, 640)
# What is kept of them and of the chunk's 32 actions (``--full_size`` keeps all).
# The denoiser has 1,097 rows then, a prime: the array takes them padded.
SMALL_VIEW_SIZE = (264, 576)
SMALL_CHUNK = 16
FPS = 15.0
ACTION_DIM = 8
# Tokens of the policy's JSON prompt around a task of twelve words.
PROMPT_TOKENS = 156
# The negative prompt: the chat template around an empty prompt, then the
# token that starts the generation.
NEGATIVE_PROMPT = [
    *(151644, 872, 198, 151645, 198),
    *(151644, 77091, 198, 151645, 151652),
]
# The first special token: text tokens are below it.
FIRST_SPECIAL_TOKEN = 151643
# The two prompts of classifier-free guidance.
BRANCHES = ("prompt", "negative")


class PolicyState(nn.Module):
    """The policy's model and what its programs hand each other: the noisy
    video latents and actions with their solver's history, and every layer's
    keys and values of both prompts, shaped as one eager pass leaves them.

    Args:
        model: The policy's ``OmniMoTModel``.
        plan: The ``SequencePlan`` of the config: which latent frames and
            actions are clean conditions.
        observation: ``prefix`` inputs, as the program takes them, and the
            ``noise``, a ``FlowState``.
    """

    def __init__(self, model, plan, observation):
        super().__init__()
        self.model = model
        self.register_buffer("video_condition", plan.video_condition_mask)
        self.register_buffer("action_condition", plan.action_condition_mask)
        self.register_buffer("action_offset", plan.action_start_frame_offset)
        self.video = SolverStream(observation["noise"].video_latents)
        self.actions = SolverStream(observation["noise"].actions)
        for branch, inputs in zip(BRANCHES, observation["prefix"]):
            with torch.no_grad():
                caches = self.understand(*inputs)
            for index, (key, value) in enumerate(caches):
                self.register_buffer(
                    f"{branch}_key_{index}", key.clone(), False
                )
                self.register_buffer(
                    f"{branch}_value_{index}", value.clone(), False
                )

    def plan(self):
        return SequencePlan(
            self.video_condition, self.action_condition, self.action_offset
        )

    def flow(self):
        return FlowState(self.video.sample, self.actions.sample)

    def caches(self, branch):
        return [
            (
                getattr(self, f"{branch}_key_{i}"),
                getattr(self, f"{branch}_value_{i}"),
            )
            for i in range(LAYERS)
        ]

    def encode_frame(self, frame):
        """The normalized latents of the observed frame: the policy's
        ``encode_video``, which reads the latents' size off a tensor of its
        inputs, values an export cannot know, cropped to the size of the
        clip's latents instead."""
        vae = self.model.network.vae
        latents = vae.encode(frame.to(vae.dtype)).latent_dist.mode()
        shape = (1, -1, 1, 1, 1)
        mean = latents.new_tensor(vae.config.latents_mean).view(shape)
        std = latents.new_tensor(vae.config.latents_std).view(shape)
        height, width = self.video.sample.shape[-2:]
        return ((latents - mean) * (1.0 / std))[..., :height, :width].float()

    def understand(self, input_ids, attention_mask, position_ids):
        """Every layer's keys and values of the understanding pathway over
        one prompt.

        The policy runs both pathways in every denoising step, but this one
        never reads the other, so it runs once, beside a generation stream
        of one placeholder token, which nothing reads.  ``position_ids`` are
        the prompt's and that token's."""
        attend = MoTAttention.two_way_attention
        caches = {}

        def keep(attention, query, key, value, *args, **kwargs):
            caches[attention.layer_idx] = (key, value)
            return attend(attention, query, key, value, *args, **kwargs)

        text_model = self.model.network.mot_backbone.model.language_model
        width = text_model.config.hidden_size
        placeholder = text_model.embed_tokens.weight.new_zeros(1, 1, width)
        with patch.object(MoTAttention, "two_way_attention", keep):
            text_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                inputs_embeds_gen=placeholder,
            )
        return [caches[index] for index in range(LAYERS)]

    def velocity(self, branch, timestep, position_ids):
        """The policy's velocity of the video latents and actions given one
        prompt, whose keys and values come from the prefix program: what the
        understanding pathway makes of its placeholder tokens is not read.

        transformers leaves out a mask that masks nothing after reading its
        values, which an export cannot know, so no mask is made here: one
        sample's keys hold no padding."""
        attend = MoTAttention.two_way_attention
        caches = self.caches(branch)

        def read(attention, query, key, value, *args, **kwargs):
            key, value = caches[attention.layer_idx]
            return attend(attention, query, key, value, *args, **kwargs)

        tokens = caches[0][0].shape[2]
        timesteps = timestep.expand(1)
        with (
            patch.object(MoTAttention, "two_way_attention", read),
            patch.object(
                modeling_cosmos3, "create_bidirectional_mask", lambda **_: None
            ),
        ):
            return self.model.predict_velocity(
                self.flow(),
                timesteps,
                timesteps,
                self.plan(),
                torch.zeros(1, tokens, dtype=torch.long),
                position_ids,
            )


class Encode(nn.Module):
    """The VAE's encoder: the observed frame's latents and the robot state,
    the clean conditions, written over the noise in their places."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, frame, robot_state):
        state = self.state
        latents = state.encode_frame(frame)
        future = state.video.sample.shape[2] - latents.shape[2]
        actions = torch.zeros_like(state.actions.sample[:, 1:])
        clean = FlowState(
            F.pad(latents, (0, 0, 0, 0, 0, future)),
            state.model.pack_actions(actions, robot_state),
        )
        ones = torch.ones(1)
        noisy = state.model.add_noise(
            clean, state.flow(), ones, ones, state.plan()
        )
        return (
            store(state.video.sample, noisy.video_latents),
            store(state.actions.sample, noisy.actions),
        )


class Prefix(nn.Module):
    """The understanding pathway over both prompts, writing the keys and
    values the denoising steps read."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, prompt, negative):
        written = []
        for branch, inputs in zip(BRANCHES, (prompt, negative)):
            for buffers, values in zip(
                self.state.caches(branch), self.state.understand(*inputs)
            ):
                written += map(store, buffers, values)
        return tuple(written)


class Denoise(nn.Module):
    """One UniPC step of the generation pathway (the policy's ``generate``,
    one round of its loop): the velocity at ``timestep`` under
    classifier-free guidance, zero on the conditions, moves the video latents
    and the actions with the step's ``solver_weights``."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, timestep, weights, position_ids, negative_position_ids):
        state, model = self.state, self.state.model
        given = state.velocity("prompt", timestep, position_ids)
        free = state.velocity("negative", timestep, negative_position_ids)
        scale = model.config.guidance_scale
        guided = FlowState(
            free.video_latents
            + scale * (given.video_latents - free.video_latents),
            free.actions + scale * (given.actions - free.actions),
        )
        velocity = model.mask_velocity(guided, state.plan())
        return (
            *state.video.advance(velocity.video_latents, weights),
            *state.actions.advance(velocity.actions, weights),
        )


class Cosmos3Nano(BuiltFamily):
    """Cosmos 3 Nano's encoding, prefix and denoising programs over a random
    observation."""

    CONFIG = "cosmos3-nano"
    stages = ("encode", "prefix", "denoise")

    def build(self):
        config = PreTrainedConfig.from_pretrained(self.name_or_path)
        config.device = "cpu"
        config.dtype = self.dtype
        config.attn_implementation = self.args.attn_implementation
        config.mot_backbone.text_config.num_hidden_layers = LAYERS
        config.mot_backbone.vision_config.depth = 0
        config.view_size, config.fps = VIEW_SIZE, FPS
        if not self.args.full_size:
            config.view_size = SMALL_VIEW_SIZE
            config.chunk_size = config.n_action_steps = SMALL_CHUNK
        config.input_features = {
            f"observation.images.{camera}": PolicyFeature(
                FeatureType.VISUAL, (3, *config.view_size)
            )
            for camera in CAMERAS
        }
        config.input_features[OBS_STATE] = PolicyFeature(
            FeatureType.STATE, (ACTION_DIM,)
        )
        config.output_features = {
            ACTION: PolicyFeature(FeatureType.ACTION, (ACTION_DIM,))
        }
        model = Cosmos3NanoPolicy(config).eval().model
        del model.network.vae.decoder
        # The policy keeps this one in float32, in which no target has a matmul.
        embedder = model.network.time_embedder.to(self.dtype)
        embedder.register_forward_pre_hook(
            lambda _, inputs: tuple(value.to(self.dtype) for value in inputs)
        )
        observation = self.observation(model)
        state = PolicyState(model, observation["plan"], observation)
        scheduler = model.make_scheduler()
        timestep = scheduler.timesteps[0]
        denoise = (
            timestep,
            solver_weights(scheduler)[0],
            *observation["position_ids"],
        )
        return state, {
            "encode": Stage(Encode(state), observation["encode"]),
            "prefix": Stage(Prefix(state), observation["prefix"]),
            "denoise": Stage(Denoise(state), denoise),
        }

    def observation(self, model):
        """A random observation at the released config's shapes: the canvas
        the policy's processor makes of the cameras' images, the padded robot
        state, both prompts, the noise, the plan of what is a clean condition
        and, for each prompt, the positions of its tokens and of the
        generation stream's."""
        config, generator = model.config, seeded()
        canvas = Cosmos3VideoCanvasProcessorStep(
            camera_keys=list(config.image_features),
            view_size=config.view_size,
            fps=config.fps,
            chunk_size=config.chunk_size,
        )
        views = {
            key: torch.rand(1, 3, *config.view_size, generator=generator)
            for key in config.image_features
        }
        clip = canvas(
            {
                TransitionKey.OBSERVATION: views,
                TransitionKey.COMPLEMENTARY_DATA: {},
            }
        )[TransitionKey.COMPLEMENTARY_DATA]
        grid = clip["video_grid_thw_gen"]
        robot_state = pad_vector(
            torch.randn(1, ACTION_DIM, generator=generator),
            config.max_action_dim,
        )
        # The state goes in front of the chunk as an action.
        num_actions = config.chunk_size + 1
        noise = FlowState(
            torch.randn(
                1, config.vae.z_dim, *grid[0].tolist(), generator=generator
            ),
            torch.randn(
                1, num_actions, config.max_action_dim, generator=generator
            ),
        )
        prompt = torch.randint(
            0, FIRST_SPECIAL_TOKEN, (1, PROMPT_TOKENS), generator=generator
        )
        plan = model.build_sequence_plan(grid, num_actions)
        prefix, position_ids = [], []
        for input_ids in (prompt, torch.tensor([NEGATIVE_PROMPT])):
            attention_mask = torch.ones_like(input_ids)
            positions = model.network.get_rope_index(
                input_ids,
                grid,
                clip["second_per_grid_ts_gen"],
                num_actions=num_actions,
                action_start_frame_offset=plan.action_start_frame_offset,
                attention_mask=attention_mask,
            )
            # The prompt's and one generation token's (``understand``).
            text_positions = positions[..., : input_ids.shape[1] + 1]
            prefix.append((input_ids, attention_mask, text_positions))
            position_ids.append(positions)
        return {
            "encode": (clip["pixel_values_videos_gen"], robot_state),
            "prefix": tuple(prefix),
            "position_ids": position_ids,
            "plan": plan,
            "noise": noise,
        }


FAMILY = Cosmos3Nano
