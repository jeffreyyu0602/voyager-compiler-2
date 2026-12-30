"""What PyTorch computes for the interpreter (``interpret.rs``), op by op."""

import functools

import torch

from voyager_compiler import _native
from voyager_compiler.codegen.bufferize.rounded_once import (  # noqa: F401
    UnsummedGemm,
    summed_gemm,
)

# PyTorch's matrix ops.  The hardware sums in float32, and the type of the
# result says in which dtype it is given; ours are told it (``OUT_DTYPE``).
_MATRIX_OPS = ("aten.linear", "aten.matmul", "aten.conv2d")


@functools.lru_cache(maxsize=None)
def _overload(target):
    """The op, and whether it can be told the dtype of its result."""
    namespace, name, *overload = target.split(".")
    packet = getattr(getattr(torch.ops, namespace), name)
    op = getattr(packet, overload[0] if overload else "default")
    names = [argument.name for argument in op._schema.arguments]
    return op, _native.OUT_DTYPE in names


def only_rounds(table):
    """Whether an argument is the table that gives each bfloat16 number
    itself, by which a ``dequantize`` rounds its result."""
    if not isinstance(table, torch.Tensor) or table.shape != (1 << 16,):
        return False
    patterns = torch.arange(1 << 16, dtype=torch.int32).to(torch.uint16)
    numbers = patterns.view(torch.bfloat16)
    is_number = numbers.isfinite()
    return torch.equal(table[is_number], numbers.to(table)[is_number])


def compute(target, args, kwargs, dtype):
    """Runs one op of PyTorch.

    Args:
        target: The op, as the op list has it: ``aten.add.Tensor``.
        args: Its arguments by place.
        kwargs: Its arguments by name.
        dtype: The dtype that holds its first result; None for a number.

    Returns:
        Its results, as a list.
    """
    if is_wide := dtype == torch.float64:
        args = [None if only_rounds(a) else a for a in args]
        if target == "aten._grouped_mm":
            # PyTorch has none in float64: that of the model library.
            target, args = "transformers.grouped_mm_fallback", args[:3]
    op, takes_dtype = _overload(target)
    if target in _MATRIX_OPS and dtype != args[0].dtype:
        args = [a.float() if isinstance(a, torch.Tensor) else a for a in args]
        return [op(*args, **kwargs).to(dtype)]
    if takes_dtype:
        kwargs = {**kwargs, _native.OUT_DTYPE: dtype}
    if isinstance(kwargs.get("dtype"), str):
        # One that only the chip has: the values are held in another.
        kwargs = {**kwargs, "dtype": dtype}
    results = op(*args, **kwargs)
    if results is None:
        return []
    if not isinstance(results, (tuple, list)):
        results = [results]
    # One that the op does not give, as the import has it.
    absent = torch.empty(0, dtype=dtype)
    results = [absent if result is None else result for result in results]
    # The interpreter reads a result's memory.
    results = [
        result.whole() if isinstance(result, UnsummedGemm) else result
        for result in results
    ]
    # Of plain numbers PyTorch makes a float32 tensor.
    return [results[0].to(dtype), *results[1:]] if is_wide else results


def filled(shape, dtype, number, more_keys, is_swapped):
    """A tensor that a nest brings along, not stored by the model.

    Args:
        shape: Its shape.
        dtype: Its dtype.
        number: What each element holds.
        more_keys: Of a causal mask, whose tiles are the first dim: how many
            more keys the last row of each tile sees than that of the one
            before, the first one that many.  The elements of the keys a row
            sees are 0.  None for no mask.
        is_swapped: Whether a tile of a causal mask has a row for each key and
            a column for each row, not the other way round.
    """
    if is_swapped:
        shape = [*shape[:-2], shape[-1], shape[-2]]
    tensor = torch.full(shape, number, dtype=dtype)
    if more_keys is not None:
        for i, tile in enumerate(tensor, 1):
            tile.triu_(i * more_keys - shape[-2] + 1)
    return tensor.transpose(-1, -2).contiguous() if is_swapped else tensor
