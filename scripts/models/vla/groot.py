"""GR00T N1.7 family (``compile_model.py gr00t-n1.7``): lerobot's GR00T N1.7
model built from the checkpoint's config with random weights, its
Cosmos-Reason2-2B (Qwen3-VL) backbone from the copy of that config
committed beside it, every stack cut to a few layers.

One action inference runs three programs, handing state through buffers:
``vision`` encodes every camera frame into its tokens and the deepstack
features; ``backbone`` runs the language model over the prompt with the
image tokens in place, then the action head's VL layer norm and
self-attention, and encodes the robot state, writing the features the
action head reads and the prompt's image and padding masks; ``denoise``
(``num_inference_timesteps`` times) reads them and the action chunk, and
writes the chunk one Euler step on.
"""

import os
from unittest.mock import patch

import torch
from lerobot.policies.groot import groot_n1_7
from lerobot.policies.groot.groot_n1_7 import GR00TN17, GR00TN17Config
from torch import nn
from transformers import Qwen3VLConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    BaseModelOutputWithDeepstackFeatures,
)
from transformers.vision_utils import (
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

from voyager_compiler import Stage

from ..built import BuiltFamily, seeded, store

# Layers kept: the vision tower's of 24, the language model's of the 16 the
# checkpoint keeps (``select_layer``, of Qwen3-VL-2B's 28), the action
# head's VL self-attention of 4.  Each kept vision layer feeds one deepstack
# merger, whose features join the kept language layers (three of 24 feed
# three in the checkpoint).
VISION_LAYERS = 2
LANGUAGE_LAYERS = 2
VL_SELF_ATTENTION_LAYERS = 2
# DiT blocks kept, of 32: they alternate cross-attention (to the prompt's
# text, then its image tokens) and self-attention, so four keep one of each
# cross-attention and two self-attention blocks.
DIT_LAYERS = 4
# The backbone's config, beside the model's (``nvidia/Cosmos-Reason2-2B`` is
# gated; lerobot hard-codes the same config).
BACKBONE_DIR = "backbone"
# The embodiment the observation is for, DROID with relative end-effector
# and joint actions: its id (the checkpoint's ``embodiment_id.json``) and
# two camera views of two frames each (its ``processor_config.json``).
EMBODIMENT_ID = 24
VIEWS = 2
FRAMES = 2
# Each frame's side after the processor's resize (``image_target_size``).
IMAGE_SIZE = 256
# Tokens of the task's text.
TASK_TOKENS = 12
# Qwen chat-template tokens around the user turn: ``<|im_start|>``,
# ``user``, a newline and ``<|im_end|>``.
IM_START, USER, NEWLINE, IM_END = 151644, 872, 198, 151645


def cut_backbone_config(path):
    """The committed backbone config, cut to the layers kept."""
    config = Qwen3VLConfig.from_pretrained(path)
    config.text_config.num_hidden_layers = LANGUAGE_LAYERS
    config.vision_config.depth = VISION_LAYERS
    config.vision_config.deepstack_visual_indexes = list(range(VISION_LAYERS))
    return config


class PolicyState(nn.Module):
    """The model and what its programs hand each other: the image tokens
    and deepstack features, the action head's VL features, the state
    features, the prompt's image and padding masks and the action chunk,
    shaped as one eager pass leaves them.

    Args:
        model: The ``GR00TN17`` model.
        observation: ``vision``, ``backbone`` and ``noise`` inputs, as the
            programs take them.
    """

    # What the backbone program writes, in order.
    BACKBONE_OUTPUTS = (
        "vl_features",
        "state_features",
        "image_mask",
        "backbone_attention_mask",
    )

    def __init__(self, model, observation):
        super().__init__()
        self.model = model
        with torch.no_grad():
            image_tokens, deepstack = self.encode_images(*observation["vision"])
            outputs = self.backbone_features(
                image_tokens, deepstack, *observation["backbone"]
            )
        self.register_buffer("image_tokens", image_tokens.clone(), False)
        self.deepstack_layers = len(deepstack)
        for index, feature in enumerate(deepstack):
            self.register_buffer(f"deepstack_{index}", feature.clone(), False)
        for name, value in zip(self.BACKBONE_OUTPUTS, outputs):
            self.register_buffer(name, value.clone(), False)
        self.register_buffer("actions", observation["noise"].clone(), False)

    def deepstack(self):
        return [
            getattr(self, f"deepstack_{i}")
            for i in range(self.deepstack_layers)
        ]

    def encode_images(
        self, pixel_values, position_ids, interp_indices, interp_weights
    ):
        """The vision tower over every frame's patches: the merged image
        tokens and the deepstack features.  The grid-derived index tensors
        are the host's (``transformers.vision_utils``).

        Each frame attends within itself, so the tower runs once per frame:
        the eager attention splits a packed sequence at its frames'
        boundaries, sizes an export cannot know, while one frame is one
        segment as long as the input."""
        visual = self.model.backbone.visual
        frames = VIEWS * FRAMES
        inputs = (pixel_values, position_ids, interp_indices, interp_weights)
        tokens, deepstack = [], []
        for frame in zip(*(value.chunk(frames) for value in inputs)):
            patches, positions, indices, weights = frame
            output = visual(
                patches.to(visual.dtype),
                grid_thw=None,
                position_ids=positions,
                interp_indices=indices,
                interp_weights=weights,
                cu_seqlens=torch.tensor(
                    [0, patches.shape[0]], dtype=torch.int32
                ),
            )
            tokens.append(output.pooler_output)
            deepstack.append(output.deepstack_features)
        deepstack = [torch.cat(layer) for layer in zip(*deepstack)]
        return torch.cat(tokens), deepstack

    def backbone_features(
        self,
        image_tokens,
        deepstack,
        input_ids,
        attention_mask,
        position_ids,
        state,
        embodiment_id,
    ):
        """The language model over the prompt with the image tokens in
        place, then the action head's input processing: the VL features,
        the state features and the prompt's image and padding masks."""
        backbone = self.model.backbone
        image = BaseModelOutputWithDeepstackFeatures(
            pooler_output=(image_tokens,),
            deepstack_features=[(feature,) for feature in deepstack],
        )
        # GR00T's own read of the last kept decoder layer's output, before
        # the final norm, with the vision program's outputs in place of the
        # images.
        features = backbone._last_decoder_layer_output(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "mm_encoder_outputs": {"image": image},
            }
        )
        head = self.model.action_head
        vl_features = head.vl_self_attention(head.vlln(features))
        state_features = head.state_encoder(state, embodiment_id)
        image_mask = input_ids == backbone.model.config.image_token_id
        return vl_features, state_features, image_mask, attention_mask == 1


class Vision(nn.Module):
    """The vision tower: every frame's patches to the image tokens and the
    deepstack features."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(
        self, pixel_values, position_ids, interp_indices, interp_weights
    ):
        image_tokens, deepstack = self.state.encode_images(
            pixel_values, position_ids, interp_indices, interp_weights
        )
        written = [store(self.state.image_tokens, image_tokens)]
        for buffer, feature in zip(self.state.deepstack(), deepstack):
            written.append(store(buffer, feature))
        return tuple(written)


class Backbone(nn.Module):
    """The language model and the action head's input processing, writing
    what the denoising steps read."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(
        self, input_ids, attention_mask, position_ids, state, embodiment_id
    ):
        outputs = self.state.backbone_features(
            self.state.image_tokens,
            self.state.deepstack(),
            input_ids,
            attention_mask,
            position_ids,
            state,
            embodiment_id,
        )
        return tuple(
            store(getattr(self.state, name), value)
            for name, value in zip(self.state.BACKBONE_OUTPUTS, outputs)
        )


class Denoise(nn.Module):
    """One Euler step of the action head (lerobot's ``denoise_step`` of
    ``get_action_with_features``): the chunk's velocity at timestep bucket
    ``timestep`` moves it by ``dt``."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, timestep, dt, embodiment_id):
        state = self.state
        head = state.model.action_head
        actions = state.actions
        action_features = head.action_encoder(actions, timestep, embodiment_id)
        positions = torch.arange(action_features.shape[1])
        action_features = action_features + head.position_embedding(
            positions
        ).unsqueeze(0)
        tokens = torch.cat((state.state_features, action_features), dim=1)
        output = head.model(
            hidden_states=tokens,
            encoder_hidden_states=state.vl_features,
            timestep=timestep,
            image_mask=state.image_mask,
            backbone_attention_mask=state.backbone_attention_mask,
        )
        velocity = head.action_decoder(output, embodiment_id)
        velocity = velocity[:, -head.action_horizon :]
        return store(actions, actions + dt * velocity)


class Groot(BuiltFamily):
    """GR00T N1.7's vision, backbone and denoising programs over a random
    observation."""

    CONFIG = "gr00t-n1.7"
    stages = ("vision", "backbone", "denoise")

    def build(self):
        path = self.name_or_path
        config = GR00TN17Config.from_pretrained(path)
        config.select_layer = LANGUAGE_LAYERS
        config.diffusion_model_cfg["num_layers"] = DIT_LAYERS
        config.vl_self_attention_cfg["num_layers"] = VL_SELF_ATTENTION_LAYERS
        config.use_flash_attention = False
        config.load_bf16 = False
        backbone_config = cut_backbone_config(os.path.join(path, BACKBONE_DIR))
        # lerobot builds the Cosmos-Reason2 backbone from its own copy of
        # the config; the family hands it the committed one, cut.
        with patch.object(
            groot_n1_7,
            "_cosmos_reason2_qwen3_vl_config",
            lambda: backbone_config,
        ):
            model = GR00TN17(config, load_backbone_weights=False)
        model.eval()
        model.backbone.model.set_attn_implementation(
            self.args.attn_implementation
        )
        model.to(self.dtype)
        observation = self.observation(model, backbone_config)
        state = PolicyState(model, observation)
        timestep = torch.zeros(1, dtype=torch.long)
        dt = torch.tensor(
            1.0 / config.num_inference_timesteps, dtype=torch.float32
        )
        embodiment_id = observation["backbone"][-1]
        return state, {
            "vision": Stage(Vision(state), observation["vision"]),
            "backbone": Stage(Backbone(state), observation["backbone"]),
            "denoise": Stage(Denoise(state), (timestep, dt, embodiment_id)),
        }

    def observation(self, model, backbone_config):
        """A random observation at the checkpoint's shapes: every frame's
        normalized patches with the grid-derived index tensors the host
        computes, the chat prompt (each frame's image tokens, then the
        task), its multimodal position ids, the padded robot state, the
        embodiment and the noise."""
        generator = seeded()
        vision = backbone_config.vision_config
        merge = vision.spatial_merge_size
        side = IMAGE_SIZE // vision.patch_size
        images = VIEWS * FRAMES
        grid = torch.tensor([[1, side, side]] * images)
        patch_values = (
            vision.in_channels
            * vision.temporal_patch_size
            * vision.patch_size**2
        )
        pixel_values = (
            torch.rand(images * side * side, patch_values, generator=generator)
            * 2.0
            - 1.0
        )
        interp_indices, interp_weights = (
            get_vision_interpolation_indices_and_weights(
                grid,
                num_grid_per_side=int(vision.num_position_embeddings**0.5),
                mode="bilinear",
                align_corners=True,
                spatial_merge_size=merge,
            )
        )
        vision_inputs = (
            pixel_values.to(self.dtype),
            get_vision_position_ids(grid, merge),
            interp_indices,
            interp_weights.to(self.dtype),
        )
        input_ids = self.prompt(backbone_config, side // merge, generator)
        attention_mask = torch.ones_like(input_ids)
        prompt = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "image_grid_thw": grid,
        }
        model.backbone._ensure_mm_token_type_ids(prompt)
        model.backbone._ensure_legacy_qwen3_position_ids(prompt)
        config = model.config
        state = torch.randn(
            1,
            config.state_history_length,
            config.max_state_dim,
            generator=generator,
        ).to(self.dtype)
        embodiment_id = torch.tensor([EMBODIMENT_ID])
        noise = torch.randn(
            1,
            config.action_horizon,
            config.max_action_dim,
            generator=generator,
        ).to(self.dtype)
        return {
            "vision": vision_inputs,
            "backbone": (
                input_ids,
                attention_mask,
                prompt["position_ids"],
                state,
                embodiment_id,
            ),
            "noise": noise,
        }

    def prompt(self, backbone_config, merged_side, generator):
        """The chat template's user turn: each frame's image tokens between
        the vision markers, then the task's random text tokens."""
        image = (
            [backbone_config.vision_start_token_id]
            + [backbone_config.image_token_id] * merged_side**2
            + [backbone_config.vision_end_token_id]
        )
        task = torch.randint(
            0, IM_START, (TASK_TOKENS,), generator=generator
        ).tolist()
        tokens = (
            [IM_START, USER, NEWLINE]
            + image * (VIEWS * FRAMES)
            + task
            + [IM_END, NEWLINE]
        )
        return torch.tensor([tokens])


FAMILY = Groot
