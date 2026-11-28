"""Denoising over a ``Program`` whose ``"denoise"`` stage updates its
state inside the graph: the step writes the next latents over the ones it
read."""

from typing import Iterable, Tuple

import torch

from voyager_compiler.quantization import Program


@torch.no_grad()
def denoise(
    program: Program, start: torch.Tensor, steps: Iterable[Tuple]
) -> torch.Tensor:
    """Run the ``"denoise"`` stage once per entry of ``steps`` from the
    latents ``start``.

    Args:
        program: A program whose ``"denoise"`` stage writes exactly one
            buffer, the latents it reads.
        start: The starting latents, written into that buffer.
        steps: Each step's positional inputs (its timestep, noise levels
            and conditioning), in order.

    Returns:
        The latents buffer after the last step.

    Raises:
        ValueError: The stage does not write exactly one buffer.
    """
    state = program.state("denoise")
    if len(state) != 1:
        raise ValueError(
            f"the denoise stage writes {sorted(state)}, not one latents buffer"
        )
    (latents,) = state.values()
    latents.copy_(start)
    for inputs in steps:
        program.run("denoise", *inputs)
    return latents
