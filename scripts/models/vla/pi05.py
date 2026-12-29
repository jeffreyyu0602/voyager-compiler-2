"""pi0.5 family (``compile_model.py pi0.5``): lerobot's pi05 policy built
from the ``lerobot/pi05_base`` config with random weights, cut as pi0 is.

Its programs are pi0's (``vla.pi0``) but for where the robot state goes:
pi0.5 writes the discretized state into the prompt, so ``prefix`` reads it
as tokens and ``denoise`` reads only the prefix cache and the action chunk;
the action expert takes the timestep through adaptive RMSNorm rather than
beside the action tokens.  Short-horizon memory (MEM) is off in the
checkpoint, so each camera is one image.
"""

import torch
from lerobot.policies.pi05 import modeling_pi05
from torch import nn

from voyager_compiler import Stage

from ..built import store
from .pi0 import Pi0, Prefix, Vision

# Tokens of the padded prompt that hold text: the task, the 32 discretized
# state values and the prompt's delimiters (of ``tokenizer_max_length``).
PROMPT_TOKENS = 64


class Denoise(nn.Module):
    """One Euler step of the action expert: the chunk's velocity at
    ``timestep``, given the prefix cache, moves it by ``dt``."""

    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, timestep, dt):
        velocity = self.state.model.denoise_step(
            prefix_pad_masks=self.state.prefix_pad_masks,
            past_key_values=self.state.prefix_kv_cache(),
            x_t=self.state.actions.float(),
            timestep=timestep,
        )
        return store(self.state.actions, self.state.actions + dt * velocity)


class Pi05(Pi0):
    """pi0.5's vision, prefix and denoising programs over a random
    observation."""

    CONFIG = "pi0.5"
    MODELING = modeling_pi05
    POLICY = modeling_pi05.PI05Policy
    PROMPT_TOKENS = PROMPT_TOKENS

    def stages_of(self, state, config, observation):
        timestep = torch.full((1,), 1.0, dtype=torch.float32)
        dt = torch.tensor(-1.0 / config.num_inference_steps)
        prefix = (observation["lang_tokens"], observation["lang_masks"])
        return {
            "vision": Stage(Vision(state), tuple(observation["images"])),
            "prefix": Stage(Prefix(state), prefix),
            "denoise": Stage(Denoise(state), (timestep, dt)),
        }


FAMILY = Pi05
