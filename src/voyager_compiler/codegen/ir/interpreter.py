"""What PyTorch computes for the interpreter (``interpret.rs``), op by op."""

import functools

import torch

# The products that the hardware sums in float32.  The type of their result
# says in which dtype it is given.
_PRODUCTS = ("aten.linear", "aten.matmul", "aten.conv2d")
_MX_PRODUCTS = (
    "quantized_ops.linear_mx",
    "quantized_ops.matmul_mx",
    "quantized_ops.conv2d_mx",
    "quantized_ops.spmm_csr",
)


@functools.lru_cache(maxsize=None)
def _overload(target):
    namespace, name, *overload = target.split(".")
    packet = getattr(getattr(torch.ops, namespace), name)
    return getattr(packet, overload[0] if overload else "default")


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
    op = _overload(target)
    if target in _PRODUCTS and dtype != args[0].dtype:
        args = [a.float() if isinstance(a, torch.Tensor) else a for a in args]
        return [op(*args, **kwargs).to(dtype)]
    if target in _MX_PRODUCTS and dtype != args[0].dtype:
        kwargs = {**kwargs, "out_dtype": dtype}
    results = op(*args, **kwargs)
    if results is None:
        return []
    return list(results) if isinstance(results, (tuple, list)) else [results]


def filled(shape, dtype, number, more_keys):
    """A tensor that a nest brings along, not stored by the model.

    Args:
        shape: Its shape.
        dtype: Its dtype.
        number: What each element holds.
        more_keys: Of a causal mask, whose tiles are the first dim: how many
            more keys the last row of each tile sees than that of the one
            before, the first one that many.  The elements of the keys a row
            sees are 0.  None for no mask.
    """
    tensor = torch.full(shape, number, dtype=dtype)
    if more_keys is not None:
        for i, tile in enumerate(tensor, 1):
            tile.triu_(i * more_keys - shape[-2] + 1)
    return tensor
