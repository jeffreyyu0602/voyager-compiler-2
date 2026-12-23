"""Alpamayo 2 Edge family (``compile_model.py alpamayo``): NVIDIA's driving
VLA (``nvidia/Alpamayo2-Edge``, code from NVlabs' ``alpamayo2_edge``
package) built from its config with random weights and cut to two layers of
each stack: the SigLIP2 vision tower, the Cosmos3-Edge language model and
the action expert, which shares the language model's cache geometry.

One trajectory inference runs four programs, handing state through
buffers: ``vision`` encodes every camera frame into its image tokens;
``prefill`` runs the language model over the prompt (frames, history
trajectory tokens and instruction) and writes every layer's keys and values
into a static cache; ``decode`` (once per reasoning token) writes one more
token's keys and values and returns its logits; ``denoise`` (ten times)
moves the action chunk one Euler step of flow matching, the expert reading
the cache: the prompt and the reasoning up to the trajectory anchor.
"""

from unittest.mock import patch

import torch
from alpamayo2_edge.config import Alpamayo2EdgeConfig
from alpamayo2_edge.models import alpamayo2_edge
from alpamayo2_edge.models.expert_utils import (
    build_expert_pos_ids_and_attn_mask,
)
from torch import nn
from transformers import DynamicCache, StaticCache
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.cosmos3_edge.modeling_cosmos3_edge import (
    ALL_ATTENTION_FUNCTIONS,
    Cosmos3EdgeVisionAttention,
    eager_attention_forward,
)
from transformers.vision_utils import get_vision_cu_seqlens

from voyager_compiler import Stage

from ..built import BuiltFamily, seeded, store

# Layers kept of each stack: SigLIP2 of 27, the language model of 28 and
# the expert, which must have as many layers as the language model.
VISION_LAYERS = 2
LANGUAGE_LAYERS = 2
# One frame of each of the six cameras, resized as the processor resizes a
# 1080 x 1920 frame into its pixel budget: 20 x 36 patches of 16 pixels.
CAMERAS = 6
FRAME_PATCHES = (20, 36)
# Text tokens before each frame (camera name and capture time) and after
# the history trajectory (the navigation instruction).
LABEL_TOKENS = 8
INSTRUCTION_TOKENS = 32
# Reasoning tokens decoded before the trajectory anchor.
REASONING_TOKENS = 32
# Euler steps of flow matching (the sampler's default).
FLOW_STEPS = 10
# Token ids below this are the backbone's text vocabulary; the trajectory
# codes start at ``traj_ids["history_id0"]``.
TEXT_TOKENS_START = 32


class PolicyState(nn.Module):
    """The model and what its programs hand each other: the frames' image
    tokens, the language model's static cache and the action chunk.

    Args:
        model: The ``Alpamayo2Edge`` model.
        image_tokens: The frames' image tokens, as the vision program
            writes them.
        cache_length: Positions of the cache: at least the prompt plus the
            reasoning.
        actions: The flow's starting noise.
    """

    def __init__(self, model, image_tokens, cache_length, actions):
        super().__init__()
        self.model = model
        self.register_buffer("image_tokens", image_tokens.clone(), False)
        text = model.config.vlm_config.text_config
        self.cache = StaticCache(config=text, max_cache_len=cache_length)
        self.cache.early_initialization(
            1,
            text.num_key_value_heads,
            text.head_dim,
            image_tokens.dtype,
            image_tokens.device,
        )
        for index, layer in enumerate(self.cache.layers):
            self.register_buffer(f"key_cache_{index}", layer.keys, False)
            self.register_buffer(f"value_cache_{index}", layer.values, False)
            self.register_buffer(
                f"cumulative_length_{index}", layer.cumulative_length, False
            )
        self.register_buffer("actions", actions.clone(), False)

    def caches(self):
        """Every layer's key and value buffers."""
        return [
            (getattr(self, f"key_cache_{i}"), getattr(self, f"value_cache_{i}"))
            for i in range(len(self.cache.layers))
        ]

    def language_model(self, input_ids, position_ids, start, **inputs):
        """The language model over ``input_ids`` at ``position_ids``, from
        cache position ``start``: writes their keys and values into the
        cache and returns the last position's logits."""
        # The cache layers take this module's buffers as they are now: an
        # export traces stand-ins for the buffers, not the tensors the
        # layers were built with.
        for index, (layer, (keys, values)) in enumerate(
            zip(self.cache.layers, self.caches())
        ):
            layer.keys, layer.values = keys, values
            layer.cumulative_length = getattr(
                self, f"cumulative_length_{index}"
            )
            layer.cumulative_length.copy_(start)
        return self.model.vlm(
            input_ids=input_ids,
            position_ids=position_ids,
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1,
            **inputs,
        ).logits


class Vision(nn.Module):
    """The vision tower and projector: every frame's patches to its image
    tokens.

    The tower attends each frame on its own, splitting its packed patches
    by lengths it reads off ``cu_seqlens``'s values, which export cannot
    see; its attention splits them by each frame's static patch count
    instead (same values).

    Args:
        state: The ``PolicyState``.
        grid: Each frame's ``(1, height, width)`` patch grid.
    """

    def __init__(self, state, grid):
        super().__init__()
        self.state = state
        self.grid = torch.tensor(grid)
        # Precomputed as transformers lets a traced vision tower take it.
        self.cu_seqlens = get_vision_cu_seqlens(self.grid)
        self.frame_patches = [height * width for _, height, width in grid]

    def forward(self, pixel_values):
        backbone = self.state.model.vlm.model
        frame_patches = self.frame_patches

        def attention(module, hidden_states, cu_seqlens, **kwargs):
            length = hidden_states.shape[0]
            query, key, value = (
                projection(hidden_states)
                .reshape(length, -1, module.head_dim)
                .transpose(0, 1)
                .unsqueeze(0)
                for projection in (module.q_proj, module.k_proj, module.v_proj)
            )
            interface = ALL_ATTENTION_FUNCTIONS.get_interface(
                module.config._attn_implementation, eager_attention_forward
            )
            frames = zip(
                *(
                    torch.split(tensor, frame_patches, dim=2)
                    for tensor in (query, key, value)
                )
            )
            output = torch.cat(
                [
                    interface(
                        module,
                        *frame,
                        attention_mask=None,
                        scaling=module.scale,
                        dropout=0.0,
                        is_causal=False,
                    )[0]
                    for frame in frames
                ],
                dim=1,
            )
            return module.out_proj(output.reshape(length, -1))

        with patch.object(Cosmos3EdgeVisionAttention, "forward", attention):
            patches = backbone.visual(
                pixel_values, grid_thw=self.grid, cu_seqlens=self.cu_seqlens
            ).last_hidden_state
        return store(self.state.image_tokens, backbone.projector(patches))


class Prefill(nn.Module):
    """The language model over the prompt at cache positions
    ``cache_position``, its image placeholders taking the vision program's
    tokens."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, input_ids, position_ids, cache_position):
        image = BaseModelOutputWithPooling(
            pooler_output=(self.state.image_tokens,)
        )
        return self.state.language_model(
            input_ids,
            position_ids,
            cache_position[0],
            mm_encoder_outputs={"image": image},
        )


class Decode(nn.Module):
    """One reasoning token through the language model at
    ``cache_position``."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, input_ids, position_ids, cache_position):
        return self.state.language_model(
            input_ids, position_ids, cache_position[0]
        )


class Denoise(nn.Module):
    """One Euler step of the expert: the chunk's velocity at ``timestep``,
    attending the cache up to the trajectory anchor and its own tokens
    without a causal mask, moves it by ``dt``."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, timestep, dt, position_ids, attention_mask):
        expert = self.state.model.expert
        actions = self.state.actions
        cache = DynamicCache()
        for index, (key, value) in enumerate(self.state.caches()):
            cache.update(key, value, index)
        embeddings = expert.action_in_proj(actions, timestep)
        hidden = expert.expert(
            inputs_embeds=embeddings,
            position_ids=position_ids,
            past_key_values=cache,
            attention_mask=attention_mask,
            use_cache=True,
            is_causal=False,
        ).last_hidden_state
        velocity = expert.action_out_proj(hidden).reshape(actions.shape)
        return store(actions, actions + dt * velocity)


class Alpamayo(BuiltFamily):
    """Alpamayo 2 Edge's vision, prefill, reasoning decode and trajectory
    denoising programs over a random observation."""

    CONFIG = "alpamayo"
    stages = ("vision", "prefill", "decode", "denoise")

    def build(self):
        config = Alpamayo2EdgeConfig.from_pretrained(self.name_or_path)
        # The model takes no config without its checkpoint's path, which it
        # loads its text tokenizer from.
        config._name_or_path = self.name_or_path
        config._attn_implementation = self.args.attn_implementation
        config.vlm_config.vision_config.num_hidden_layers = VISION_LAYERS
        config.vlm_config.text_config.num_hidden_layers = LANGUAGE_LAYERS
        config.expert_config.llm_config.num_hidden_layers = LANGUAGE_LAYERS
        # The text tokenizer only decodes the reasoning into words, which no
        # program does; its 17 MB vocabulary is not committed.
        with patch.object(
            alpamayo2_edge, "build_alpamayo2_edge_tokenizer", lambda *_: None
        ):
            model = alpamayo2_edge.Alpamayo2Edge(config)
        model = model.to(self.dtype).eval()
        generator = seeded()
        grid = [[1, *FRAME_PATCHES]] * CAMERAS
        patch_size = config.vlm_config.vision_config.patch_size
        pixels = torch.rand(
            CAMERAS * FRAME_PATCHES[0] * FRAME_PATCHES[1],
            3 * patch_size**2,
            generator=generator,
        )
        pixels = (pixels * 2.0 - 1.0).to(self.dtype)
        prompt, token_types = self.prompt(config, generator)
        reasoning = torch.randint(
            TEXT_TOKENS_START,
            config.traj_ids["history_id0"],
            (1, REASONING_TOKENS),
            generator=generator,
        )
        # The trajectory anchor ends the reasoning.
        reasoning[0, -1] = config.traj_ids["future_start"]
        prompt_length = prompt.shape[1]
        prefix_length = prompt_length + REASONING_TOKENS
        # Rounded up to whole vector-lane blocks, so the cache stays
        # block-aligned; the denoising masks the positions past the prefix.
        lanes = self.config.vector_lanes
        cache_length = -(-prefix_length // lanes) * lanes
        backbone = model.vlm.model
        with torch.no_grad():
            positions, rope_deltas = backbone.get_rope_index(
                prompt, token_types, torch.tensor(grid)
            )
            image_tokens = torch.cat(
                backbone.get_image_features(
                    pixels, torch.tensor(grid), return_dict=True
                ).pooler_output
            )
        dims = model.expert.action_space.get_action_space_dims()
        noise = torch.randn(1, *dims, generator=generator)
        state = PolicyState(model, image_tokens, cache_length, noise)
        decode_inputs = [
            {
                "input_ids": reasoning[:, step : step + 1],
                "position_ids": (
                    torch.full((3, 1, 1), prompt_length + step) + rope_deltas
                ),
                "cache_position": torch.tensor([prompt_length + step]),
            }
            for step in range(REASONING_TOKENS)
        ]
        prefill = Prefill(state)
        prefill_inputs = (prompt, positions, torch.arange(prompt_length))
        decode = Decode(state)
        # The prompt and the reasoning fill the cache the denoising reads.
        with torch.no_grad():
            prefill(*prefill_inputs)
            for inputs in decode_inputs:
                decode(**inputs)
        expert_positions, attention_mask = build_expert_pos_ids_and_attn_mask(
            offset=torch.tensor([prefix_length]),
            rope_deltas=rope_deltas,
            kv_cache_seq_len=cache_length,
            n_diffusion_tokens=dims[0],
            b_star=1,
            device=prompt.device,
            prefix_mask=torch.ones_like(prompt),
        )
        timestep = torch.zeros(1, 1, 1)
        dt = torch.full((1, 1, 1), 1.0 / FLOW_STEPS)
        denoise = (timestep, dt, expert_positions, attention_mask)
        return state, {
            "vision": Stage(Vision(state, grid), (pixels,)),
            "prefill": Stage(prefill, prefill_inputs),
            "decode": Stage(decode, kwargs=decode_inputs[0]),
            "denoise": Stage(Denoise(state), denoise),
        }

    @staticmethod
    def prompt(config, generator):
        """A random driving prompt: each camera's label then its frame's
        image placeholders, the history trajectory's codes, then the
        instruction; returns its ids and their modality (1 for an image
        placeholder, else 0)."""
        vlm = config.vlm_config
        traj = config.traj_ids
        frame_tokens = FRAME_PATCHES[0] * FRAME_PATCHES[1]
        frame_tokens //= vlm.vision_config.spatial_merge_size**2

        def text(count):
            return torch.randint(
                TEXT_TOKENS_START,
                traj["history_id0"],
                (count,),
                generator=generator,
            ).tolist()

        ids = []
        for _ in range(CAMERAS):
            ids += text(LABEL_TOKENS) + [vlm.vision_start_token_id]
            ids += [vlm.image_token_id] * frame_tokens
            ids += [vlm.vision_end_token_id]
        history = torch.randint(
            0,
            config.history_vocab_size,
            (config.tokens_per_history_traj,),
            generator=generator,
        )
        ids += [traj["history_start"]]
        ids += (history + traj["history_id0"]).tolist()
        ids += [traj["history_end"]] + text(INSTRUCTION_TOKENS)
        prompt = torch.tensor([ids])
        return prompt, (prompt == vlm.image_token_id).int()


FAMILY = Alpamayo
