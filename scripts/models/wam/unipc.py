"""The UniPC solver the world action models integrate their flow with, as a
step a program can run: a stream's state and the weights of each step."""

import operator
from functools import reduce

import numpy as np
import torch
from diffusers import UniPCMultistepScheduler
from torch import nn

from ..built import store

# The training timesteps a flow's noise levels from 0 to 1 stand for.
TRAIN_TIMESTEPS = 1000


def flow_scheduler(steps, shift):
    """The UniPC scheduler of Wan's and Cosmos' flows: ``steps`` noise levels
    evenly spaced from the highest down to 0, each moved up by ``shift``."""
    scheduler = UniPCMultistepScheduler(
        num_train_timesteps=TRAIN_TIMESTEPS,
        prediction_type="flow_prediction",
        use_flow_sigmas=True,
    )
    highest = 1.0 - 1.0 / TRAIN_TIMESTEPS
    levels = np.linspace(highest, 0.0, steps + 1)[:-1]
    scheduler.set_timesteps(
        sigmas=shift * levels / (1.0 + (shift - 1.0) * levels)
    )
    return scheduler


def solver_weights(scheduler):
    """The weights of every step of ``scheduler``, ``[steps, 3, 5]``.

    A UniPC step of order two is, for every element alike, a weighted sum of
    five terms: the sample, its velocity, the last step's corrected sample
    and the clean samples predicted one and two steps before.  It has three
    results: the next sample, this step's corrected sample and its predicted
    clean sample.  Their weights are what the scheduler makes of unit terms.

    Args:
        scheduler: A new ``UniPCMultistepScheduler`` with its timesteps set.
    """
    sample, velocity, corrected, previous, older = torch.eye(5).split(1)
    steps = []
    for index, timestep in enumerate(scheduler.timesteps):
        if index > 0:
            scheduler.last_sample = corrected
            scheduler.model_outputs = [older, previous]
        advanced = scheduler.step(velocity, timestep, sample).prev_sample
        results = (
            advanced,
            scheduler.last_sample,
            scheduler.model_outputs[-1],
        )
        steps.append(torch.cat(results))
    return torch.stack(steps)


class SolverStream(nn.Module):
    """One stream of the flow, such as the actions, and what its solver
    remembers of the steps before.

    Args:
        noise: The sample the flow starts from.
    """

    def __init__(self, noise):
        super().__init__()
        self.register_buffer("sample", noise.clone(), False)
        for name in ("corrected", "previous", "older"):
            self.register_buffer(name, torch.zeros_like(noise), False)

    def advance(self, velocity, weights):
        """Move the sample one step on by its ``velocity``, with the step's
        ``solver_weights``."""
        terms = (
            self.sample,
            velocity,
            self.corrected,
            self.previous,
            self.older,
        )
        advanced, corrected, predicted = (
            reduce(operator.add, (w * term for w, term in zip(row, terms)))
            for row in weights
        )
        return (
            store(self.older, self.previous),
            store(self.previous, predicted),
            store(self.corrected, corrected),
            store(self.sample, advanced),
        )
