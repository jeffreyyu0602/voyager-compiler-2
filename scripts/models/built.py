"""Families of models built from their committed configs with random
weights and compiled as stages the family builds: modules over one model's
parameters and buffers that hand each other state through buffers they
share (an encoder's output, a cache, a recurrent state, latents)."""

from typing import Dict, Tuple

import torch

from voyager_compiler import Program, Stage
from voyager_compiler.cli_args import model_dtype
from voyager_compiler.driver import Family

from . import config_dir


def seeded(seed=0):
    """A random generator started from ``seed``, so every input a family
    draws is the same on every run."""
    return torch.Generator().manual_seed(seed)


def store(buffer, value):
    """Write ``value`` over the whole of ``buffer``, in place, as a stage
    hands state to the next one; returns ``buffer``."""
    return buffer.copy_(value.to(buffer.dtype))


class BuiltFamily(Family):
    """A model built from its committed config (``CONFIG``) with random
    weights, whose stages ``build`` returns in the order they run, named as
    ``stages`` lists them.  The stages compile in that order too.
    """

    # The model's folder under ``scripts/models/configs``.
    CONFIG = None

    @classmethod
    def check_args(cls, args, parser):
        super().check_args(args, parser)
        if not args.random_weights:
            parser.error(
                f"{args.model} is built from its config: pass --random_weights"
            )

    def __init__(self, args, config):
        super().__init__(args, config)
        self.dtype = model_dtype(args)
        # A family built from a library's default config commits none.
        self.name_or_path = args.model_name_or_path or (
            None if self.CONFIG is None else config_dir(self.CONFIG)
        )
        self.model, self.built = self.build()
        if tuple(self.built) != self.stages:
            raise ValueError(f"{type(self).__name__} builds {list(self.built)}")

    def build(self) -> Tuple[torch.nn.Module, Dict[str, Stage]]:
        """The model, in eval mode and the compile's dtype, and its stages
        by name, in the order they run."""
        raise NotImplementedError

    def rewrite(self, graph, name):
        """Rewrite stage ``name``'s exported graph before quantization."""

    def program(self, quantizer, names):
        return Program(
            self.model,
            quantizer,
            {name: self.built[name] for name in names},
            rewrite=self.rewrite,
            config=self.config,
            model_dtype=self.dtype,
        )

    def calibration(self, names):
        """The stages on their examples, in order, so each sees the state
        the ones before it leave, ``--calibration_steps`` times."""
        calls = [
            (name, self.built[name].args, self.built[name].kwargs or {})
            for name in names
        ]
        return [calls] * self.args.calibration_steps
