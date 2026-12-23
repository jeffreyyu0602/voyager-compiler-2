"""MolmoAct2 family (``compile_model.py molmoact2``): lerobot's MolmoAct2
model (its vendored copy of the checkpoint's code) built from the
checkpoint's config with random weights, every stack cut to two layers.

One continuous action inference runs three programs, handing state through
buffers: ``vision`` encodes every camera's image into its pooled tokens;
``prefix`` runs the language model over the prompt with the image tokens
added in place, and the action expert's projection of every layer's keys
and values, writing that context and the cross-attention mask; ``denoise``
(``flow_matching_num_steps`` times) reads them and the action chunk, and
writes the chunk one Euler step on.
"""

import json
import os

import numpy as np
import torch
from lerobot.policies.molmoact2.molmoact2_hf_model import (
    configuration_molmoact2,
    image_processing_molmoact2,
)
from lerobot.policies.molmoact2.molmoact2_hf_model.modeling_molmoact2 import (
    ActionExpertContext,
    MolmoAct2ForConditionalGeneration,
)
from torch import nn

from voyager_compiler import Stage

from ..built import BuiltFamily, seeded, store

# Layers kept: the language model's of 36, the action expert's as many (one
# expert block per language layer), the vision transformer's of the 25 its
# adapter reads (27 built).  The adapter concatenates two layers' features,
# the later first: the two kept layers, the second first.
LANGUAGE_LAYERS = 2
VISION_LAYERS = 2
ADAPTER_VIT_LAYERS = [-1, -2]
# The embodiment the observation is for, DROID's Franka arm (the
# checkpoint's ``norm_stats.json``, tag ``franka_droid``): its cameras, its
# state and action widths and its action chunk.
CAMERAS = 3
STATE_DIM = 8
ACTION_DIM = 8
ACTION_HORIZON = 15
# Each camera image's side before the processor resizes it.
IMAGE_SIZE = 256
# Tokens of the prompt's text: the task, then the rest of the robot prompt
# around the setup, the state and the control mode.
TASK_TOKENS = 12
PROMPT_TOKENS = 40
# The processor's config, beside the model's.
PROCESSOR_CONFIG = "processor_config.json"
# Qwen chat-template tokens: ``<|im_start|>``, ``<|im_end|>``, a newline,
# and the ``user`` and ``assistant`` turn openers.
IM_START, IM_END, NEWLINE = 151644, 151645, 198
USER_TURN, ASSISTANT_TURN = [872, NEWLINE], [77091, NEWLINE]


def draw_zeroed_linears(expert, config):
    """Draw the action expert's zero-initialized linears (its adaptive
    norms' modulations and its output layer, zero so a fresh expert starts
    as the identity) at random, as the rest of the model's weights: zeros
    would leave every block's residual branch and the velocity zero."""
    for module in expert.modules():
        if isinstance(module, nn.Linear) and not module.weight.any():
            nn.init.normal_(module.weight, std=config.initializer_range)


class PolicyState(nn.Module):
    """The model and what its programs hand each other: every camera's
    pooled image tokens, every layer's projected key and value context, the
    cross-attention mask and the action chunk, shaped as one eager pass
    leaves them.

    Args:
        model: The ``MolmoAct2ForConditionalGeneration``.
        observation: ``vision``, ``prefix`` and ``noise`` inputs, as the
            programs take them.
    """

    def __init__(self, model, observation):
        super().__init__()
        self.model = model
        with torch.no_grad():
            image_tokens = self.encode_images(*observation["vision"])
            contexts, cross_mask = self.action_context(
                image_tokens, *observation["prefix"]
            )
        self.register_buffer("image_tokens", image_tokens.clone(), False)
        self.layers = len(contexts)
        for index, (key, value) in enumerate(contexts):
            self.register_buffer(f"key_context_{index}", key.clone(), False)
            self.register_buffer(f"value_context_{index}", value.clone(), False)
        self.register_buffer("cross_mask", cross_mask.clone(), False)
        self.register_buffer("actions", observation["noise"].clone(), False)

    def contexts(self):
        return [
            (
                getattr(self, f"key_context_{i}"),
                getattr(self, f"value_context_{i}"),
            )
            for i in range(self.layers)
        ]

    def encode_images(self, images, token_pooling):
        """The vision backbone over every camera's crops: the pooled image
        tokens, in prompt order."""
        return self.model.model.vision_backbone(images, token_pooling)

    def action_context(
        self,
        image_tokens,
        input_ids,
        attention_mask,
        token_type_ids,
        image_positions,
        encoder_mask,
    ):
        """The language model over the prompt, then the action expert's
        context: every layer's projected keys and values and the
        cross-attention mask.  The checkpoint has no depth gate
        (``action_expert_depth_gate``): the keys and values reach the expert
        as the language model leaves them.

        The model's ``build_input_embeddings`` adds the image tokens to the
        embeddings of the prompt's image patch tokens after checking their
        counts match, a branch on the prompt's contents an export cannot
        take; this adds them at ``image_positions``, the positions of those
        tokens, which the host reads off the same prompt."""
        model = self.model.model
        embeddings = model.transformer.wte(input_ids)
        flat = embeddings.reshape(-1, embeddings.shape[-1])
        flat = flat.index_add(0, image_positions, image_tokens.to(flat.dtype))
        outputs = model(
            inputs_embeds=flat.reshape_as(embeddings),
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            use_cache=True,
        )
        layer_states = model._extract_kv_states(outputs.past_key_values)
        expert = model.action_expert
        context = expert.prepare_context(
            encoder_kv_states=layer_states,
            encoder_attention_mask=encoder_mask,
            batch_size=input_ids.shape[0],
            seq_len=ACTION_HORIZON,
            device=input_ids.device,
            dtype=embeddings.dtype,
        )
        return context.kv_contexts, context.cross_mask


class Vision(nn.Module):
    """The vision backbone: every camera's crops to its pooled tokens."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, images, token_pooling):
        tokens = self.state.encode_images(images, token_pooling)
        return store(self.state.image_tokens, tokens)


class Prefix(nn.Module):
    """The language model over the prompt and the action expert's context,
    writing what the denoising steps read."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(
        self,
        input_ids,
        attention_mask,
        token_type_ids,
        image_positions,
        encoder_mask,
    ):
        contexts, cross_mask = self.state.action_context(
            self.state.image_tokens,
            input_ids,
            attention_mask,
            token_type_ids,
            image_positions,
            encoder_mask,
        )
        written = []
        for (key_buffer, value_buffer), (key, value) in zip(
            self.state.contexts(), contexts
        ):
            written += [store(key_buffer, key), store(value_buffer, value)]
        written.append(store(self.state.cross_mask, cross_mask))
        return tuple(written)


class Denoise(nn.Module):
    """One Euler step of the action expert (``_run_action_flow_loop``'s
    body): the chunk's velocity at ``timestep``, with the padded action
    dimensions masked, moves it by ``dt``."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, timestep, dt, action_dim_is_pad):
        state = self.state
        model = state.model.model
        expert = model.action_expert
        actions = state.actions
        modulation = expert.prepare_modulation_cache([timestep])[0]
        rope = expert.blocks[0].self_attn.rope
        context = ActionExpertContext(
            kv_contexts=state.contexts(),
            cross_mask=state.cross_mask,
            self_mask=None,
            valid_action=None,
            rope_cache=rope.build_cache(
                seq_len=actions.shape[1],
                device=actions.device,
                dtype=state.cross_mask.dtype,
            ),
        )
        velocity = expert.forward_with_context(
            actions,
            modulation.conditioning,
            context=context,
            modulation=modulation,
        )
        velocity = model._mask_action_dim_tensor(
            velocity, action_dim_is_pad=action_dim_is_pad, enabled=True
        )
        stepped = model._mask_action_dim_tensor(
            actions + dt * velocity,
            action_dim_is_pad=action_dim_is_pad,
            enabled=True,
        )
        return store(actions, stepped)


class MolmoAct2(BuiltFamily):
    """MolmoAct2's vision, prefix and denoising programs over a random
    observation."""

    CONFIG = "molmoact2"
    stages = ("vision", "prefix", "denoise")

    def build(self):
        path = self.name_or_path
        config = configuration_molmoact2.MolmoAct2Config.from_pretrained(path)
        config.text_config.num_hidden_layers = LANGUAGE_LAYERS
        config.action_expert_config.num_layers = LANGUAGE_LAYERS
        config.vit_config.num_hidden_layers = VISION_LAYERS
        config.adapter_config.vit_layers = ADAPTER_VIT_LAYERS
        config.max_action_horizon = ACTION_HORIZON
        # The language model, the vision transformer and its pooling take
        # the command line's attention; the action expert always runs
        # ``scaled_dot_product_attention``.
        for part in (
            config.text_config,
            config.vit_config,
            config.adapter_config,
        ):
            part._attn_implementation = self.args.attn_implementation
        model = MolmoAct2ForConditionalGeneration(config).eval()
        draw_zeroed_linears(model.model.action_expert, config)
        model.to(self.dtype)
        observation = self.observation(model, path)
        state = PolicyState(model, observation)
        steps = config.flow_matching_num_steps
        timestep = torch.zeros(1, dtype=torch.float32)
        dt = torch.tensor(1.0 / steps, dtype=torch.float32)
        return state, {
            "vision": Stage(Vision(state), observation["vision"]),
            "prefix": Stage(Prefix(state), observation["prefix"]),
            "denoise": Stage(
                Denoise(state),
                (timestep, dt, observation["action_dim_is_pad"]),
            ),
        }

    def observation(self, model, path):
        """A random observation at the checkpoint's shapes: every camera's
        crops and token pooling table from the checkpoint's image
        processor, the robot prompt (each camera's image tokens, then the
        chat turn with the task, the discrete state and the action output
        token), its image-token and cross-attention masks, the padded
        action dimensions and the noise."""
        generator = seeded()
        with open(os.path.join(path, PROCESSOR_CONFIG)) as file:
            settings = json.load(file)["image_processor"]
        for key in ("auto_map", "image_processor_type"):
            settings.pop(key)
        processor = image_processing_molmoact2.MolmoAct2ImageProcessor(
            **settings
        )
        images = torch.randint(
            0, 256, (CAMERAS, IMAGE_SIZE, IMAGE_SIZE, 3), generator=generator
        )
        processed = processor.preprocess(
            list(images.numpy().astype(np.uint8)), return_tensors="pt"
        )
        input_ids = self.prompt(model, processed["image_grids"], generator)
        crops, token_pooling = model.model.build_batched_images(
            input_ids=input_ids,
            pixel_values=processed["pixel_values"],
            image_token_pooling=processed["image_token_pooling"],
            image_grids=processed["image_grids"],
            image_num_crops=processed["image_num_crops"],
        )
        config = model.config
        image_tokens = torch.tensor(
            [
                config.image_start_token_id,
                config.low_res_image_start_token_id,
                config.image_patch_id,
                config.image_col_id,
                config.image_end_token_id,
            ]
        )
        token_type_ids = torch.isin(input_ids, image_tokens)
        attention_mask = torch.ones_like(input_ids)
        image_positions = (
            (input_ids.reshape(-1) == config.image_patch_id).nonzero().view(-1)
        )
        encoder_mask = model.model._get_encoder_attention_mask(
            input_ids, attention_mask
        )
        action_dim_is_pad = torch.ones(
            1, config.max_action_dim, dtype=torch.bool
        )
        action_dim_is_pad[:, :ACTION_DIM] = False
        noise = torch.randn(
            1, ACTION_HORIZON, config.max_action_dim, generator=generator
        )
        noise = model.model._mask_action_dim_tensor(
            noise.to(self.dtype),
            action_dim_is_pad=action_dim_is_pad,
            enabled=True,
        )
        return {
            "vision": (crops.to(self.dtype), token_pooling),
            "prefix": (
                input_ids,
                attention_mask,
                token_type_ids,
                image_positions,
                encoder_mask,
            ),
            "action_dim_is_pad": action_dim_is_pad,
            "noise": noise,
        }

    def prompt(self, model, image_grids, generator):
        """The robot prompt's tokens: BOS, each camera's image tokens (the
        processor's ``get_image_tokens`` layout for a resized image: the
        start token, a row of patch tokens and a column token per pooled
        row, the end token), then the chat turns with the task's text, the
        discrete state between its markers and the action output token;
        text tokens are random."""
        config = model.config
        tokens = [config.bos_token_id]
        for rows, columns, _, _ in image_grids.tolist():
            row = [config.image_patch_id] * columns + [config.image_col_id]
            tokens += (
                [config.image_start_token_id]
                + row * rows
                + [config.image_end_token_id]
            )

        def text(count):
            return torch.randint(
                0, IM_START, (count,), generator=generator
            ).tolist()

        state = torch.randint(
            0, config.num_state_tokens, (STATE_DIM,), generator=generator
        )
        tokens += (
            [IM_START]
            + USER_TURN
            + text(TASK_TOKENS)
            + text(PROMPT_TOKENS)
            + [config.state_start_token_id]
            + (state + config.state_token_start_id).tolist()
            + [config.state_end_token_id]
            + [IM_END, NEWLINE, IM_START]
            + ASSISTANT_TURN
            + [config.action_output_token_id]
        )
        return torch.tensor([tokens])


FAMILY = MolmoAct2
