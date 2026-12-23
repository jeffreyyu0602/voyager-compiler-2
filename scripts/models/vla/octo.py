"""Octo-Base 1.5 family (``compile_model.py octo-base-1.5``): the PyTorch
port of Octo (``emb-ai/octo-pytorch``, the configuration of its converted
checkpoint ``theguy21/octo-base-1.5-pytorch``) built with random weights,
its block transformer and its T5-Base language encoder each cut to two
layers.

One action inference runs two programs, handing state through buffers:
``transformer`` encodes the task's instruction (T5) and the window's
primary and wrist images, runs the block transformer over task,
observation and readout tokens and writes the action readout's tokens;
``denoise`` (twenty times) reads them and the noisy action chunk, and
writes the chunk one DDPM step on.
"""

import json
import os
from unittest.mock import patch

import jax
import torch
import transformers
from torch import nn

from voyager_compiler import Stage

from ..built import BuiltFamily, seeded, store

# The port's modules annotate keys with ``jax.random.KeyArray``, which jax
# no longer has; the converted checkpoint's own example adds this alias.
if not hasattr(jax.random, "KeyArray"):
    jax.random.KeyArray = jax.Array

# The port imports jax and flax: deferred until the alias above exists.
from octo.model.components.base_pt import TokenGroupPt  # noqa: E402
from octo.model.octo_module_pt import OctoModulePt  # noqa: E402

# Layers kept: the block transformer of 12, the T5 encoder of 12.
TRANSFORMER_LAYERS = 2
LANGUAGE_LAYERS = 2
# The language encoder's config, beside the model's.
T5_DIR = "t5-base"
# The model's cameras: the primary at 256 x 256, the wrist at 128 x 128.
IMAGE_SIZES = {"image_primary": 256, "image_wrist": 128}
# Tokens of the padded instruction (the text processor's ``max_length``)
# and how many of them hold text.
INSTRUCTION_TOKENS = 16
TASK_TOKENS = 10
# The readout the action head reads.
READOUT = "readout_action"


class PolicyState(nn.Module):
    """The model and what its programs hand each other: the action
    readout's tokens and the action chunk.

    Args:
        module: The ``OctoModulePt``.
        readout: The readout's tokens, as the transformer leaves them.
        actions: The chunk's starting noise.
        dtype: The dtype the programs compute in.
    """

    def __init__(self, module, readout, actions, dtype):
        super().__init__()
        self.module = module
        self.dtype = dtype
        self.register_buffer("readout", readout.clone(), False)
        self.register_buffer("actions", actions.clone(), False)

    def autocast(self):
        """Autocast in the programs' dtype over the float32 model: the port
        is written for float32, feeding float32 into its image encoders,
        readouts and action head (``normalize_images``,
        ``action_heads_pt``), so its parameters stay float32 and its
        GEMMs run in ``dtype``, as mixed precision runs it."""
        return torch.autocast("cpu", dtype=self.dtype)


class Transformer(nn.Module):
    """The tokenizers and the block transformer over one observation
    window and the task, writing the action readout's tokens."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(
        self,
        image_primary,
        image_wrist,
        input_ids,
        attention_mask,
        timestep_pad_mask,
    ):
        observations = {
            "image_primary": image_primary,
            "image_wrist": image_wrist,
            "timestep_pad_mask": timestep_pad_mask,
            "pad_mask_dict": {
                "image_primary": timestep_pad_mask,
                "image_wrist": timestep_pad_mask,
                "timestep": timestep_pad_mask,
            },
        }
        batch = input_ids.shape[0]
        tasks = {
            "language_instruction": {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            },
            "pad_mask_dict": {
                "language_instruction": torch.ones(batch, dtype=torch.bool)
            },
        }
        with self.state.autocast():
            # As ``sample_actions`` runs it: the block transformer builds
            # its attention rules' mask token by token on the first call
            # and keeps it.
            outputs = self.state.module.octo_transformer(
                observations,
                tasks,
                timestep_pad_mask,
                train=False,
                save_attention_mask=True,
            )
        return store(self.state.readout, outputs[READOUT].tokens)


class Denoise(nn.Module):
    """One DDPM step of the diffusion action head (its ``predict_action``
    loop body): the noise it predicts for the chunk at step ``time`` takes
    the chunk one step back, with fresh noise ``noise`` added on every
    step but the last.  Every action dimension is the embodiment's, so the
    head's action mask keeps them all."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, time, noise):
        head = self.state.module.heads["action"]
        actions = self.state.actions
        readout = self.state.readout
        mask = torch.ones(readout.shape[:-1], dtype=torch.bool)
        outputs = {READOUT: TokenGroupPt(readout, mask)}
        input_time = torch.broadcast_to(time, (*actions.shape[:-1], 1))
        with self.state.autocast():
            eps_pred = head(outputs, time=input_time, noisy_actions=actions)
        alpha_1 = 1 / torch.sqrt(head.alphas[time])
        alpha_2 = (1 - head.alphas[time]) / torch.sqrt(
            1 - head.alpha_hats[time]
        )
        stepped = alpha_1 * (actions - alpha_2 * eps_pred)
        stepped = stepped + (time > 0) * (torch.sqrt(head.betas[time]) * noise)
        stepped = torch.clip(stepped, -head.max_action, head.max_action)
        return store(actions, stepped)


class Octo(BuiltFamily):
    """Octo's transformer and denoising programs over a random
    observation."""

    CONFIG = "octo-base-1.5"
    stages = ("transformer", "denoise")

    def build(self):
        with open(os.path.join(self.name_or_path, "config.json")) as file:
            config = json.load(file)
        model_config = config["model"]
        model_config["transformer_kwargs"]["num_layers"] = TRANSFORMER_LAYERS
        language = transformers.AutoConfig.from_pretrained(
            os.path.join(self.name_or_path, T5_DIR)
        )
        language.num_layers = LANGUAGE_LAYERS
        # The language tokenizer loads T5 by its hub name; it is built from
        # the committed config instead, with random weights.
        with (
            patch.object(
                transformers.AutoConfig,
                "from_pretrained",
                lambda *_: language,
            ),
            patch.object(
                transformers.T5EncoderModel,
                "from_pretrained",
                lambda *_: transformers.T5EncoderModel(language),
            ),
        ):
            module = OctoModulePt.create(**model_config).eval()
        generator = seeded()
        window = config["window_size"]
        images = [
            torch.rand(1, window, 3, size, size, generator=generator) * 255.0
            for size in IMAGE_SIZES.values()
        ]
        input_ids = torch.randint(
            0, language.vocab_size, (1, INSTRUCTION_TOKENS), generator=generator
        )
        attention_mask = torch.zeros(1, INSTRUCTION_TOKENS, dtype=torch.long)
        attention_mask[:, :TASK_TOKENS] = 1
        timestep_pad_mask = torch.ones(1, window, dtype=torch.bool)
        observation = (
            *images,
            input_ids,
            attention_mask,
            timestep_pad_mask,
        )
        head = module.heads["action"]
        readouts = model_config["readouts"]["action"]
        readout = torch.zeros(
            1, window, readouts, model_config["token_embedding_size"]
        )
        chunk = head.action_horizon * head.action_dim
        actions = torch.randn(1, window, chunk, generator=generator)
        state = PolicyState(module, readout, actions, self.dtype)
        transformer = Transformer(state)
        with torch.no_grad():
            transformer(*observation)
        time = torch.tensor(head.diffusion_steps - 1)
        noise = torch.randn(1, window, chunk, generator=generator)
        return state, {
            "transformer": Stage(transformer, observation),
            "denoise": Stage(Denoise(state), (time, noise)),
        }


FAMILY = Octo
