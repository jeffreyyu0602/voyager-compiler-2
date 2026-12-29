"""Whether an attention is faster on the array or as products of VectorE.

Both take a step for a set of keys or for many of them, depending on the tiles
that the planner finds, so that it is asked for the price of either.
"""

import functools
from dataclasses import replace
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from voyager_compiler import _native
from voyager_compiler.codegen.node_info import get_dtype_width
from voyager_compiler.shape_prop import get_arg_value

_NAME = "attention"


def is_faster_whole(op, config) -> bool:
    """``Backend.takes_attention``: whether the kernels of attention ``op``
    cost no more than those of its products and sums.

    Args:
        op: The ``scaled_dot_product_attention``, its operands' values known.
        config: The ``TrainiumConfig``.
    """
    mask = get_arg_value(op, 3, "attn_mask", None)
    operands = [*op.args[:3], *([] if mask is None else [mask])]
    shapes = tuple(tuple(operand.shape) for operand in operands)
    whole, written_out = (
        _price(shapes, op.value.dtype, replace(config, keeps_attentions=keeps))
        for keeps in (True, False)
    )
    return whole <= written_out


class _Attention(torch.nn.Module):
    def forward(self, query, key, value, mask=None):
        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask,
            enable_gqa=query.shape[:-2] != key.shape[:-2],
        )


@functools.lru_cache(maxsize=None)
def _price(shapes, dtype, config) -> int:
    """What the kernels of a program of one attention take, in cycles."""
    # Lowering a program reaches the backends.
    from voyager_compiler.program import Program, Stage

    model = _Attention()
    # One element stands for all: only the shapes are read.
    inputs = tuple(torch.zeros((), dtype=dtype).expand(s) for s in shapes)
    program = Program(model, None, {_NAME: Stage(model, inputs)}, config=config)
    program.convert()
    program.transform()
    module, _, dtypes = _native.import_fx(program.graphs[_NAME])
    asked = SimpleNamespace(
        priced=True,
        exact=False,
        latency_weight=1.0,
        threads=1,
        contents={},
        scopes={},
        replay=None,
        unwritable=[],
    )
    backend = _native.TrainiumBackend(config)
    fused = backend.fuse(module, dtypes, get_dtype_width, asked, [])
    return sum(cycles for _, (cycles, _) in fused.kernels)
