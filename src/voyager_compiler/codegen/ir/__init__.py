"""The compiler's IR: a module of operations and regions, in Rust.

``_native.import_fx`` reads an FX graph into it, and ``interpret`` runs it on
tensors.  The op list is closed: the ATen ops of ``aten_classifier`` and our
``quantized_ops``, whose schemas are PyTorch's and are handed over here, and
the ops of our own that ``ops.rs`` lists.  Our copies of
PyTorch's ops that take the dtype of their result are not on the list: here the
type of the result says it.
"""

import re
from types import SimpleNamespace as Record

import torch

from voyager_compiler import _native
from voyager_compiler import ops as _register_ops  # noqa: F401
from voyager_compiler.codegen.aten_classifier import (
    accepted_ops,
    elementwise_ops,
    is_compute_op,
)

# What an ``out`` overload can lack: ``out`` itself has them.
_TOLD_BY_OUT = {"dtype", "layout", "device", "pin_memory"}


def interpret(module, inputs, parameter, dtypes, seen=None, is_wide=False):
    """Runs ``module`` on tensors, at any stage.

    Args:
        module: The module.
        inputs: What its function takes: tensors on the CPU, or numbers.  One
            it writes, such as a cache, is written in place.
        parameter: Gives the tensor of a parameter, by its path in the model.
        dtypes: The dtypes PyTorch holds its values in (``import_fx``).
        seen: Called behind each operation, if given, as ``seen(name, op,
            arguments, results)``: the operation's name, the op's, its
            arguments by the names of its schema, each buffer as a tensor on
            its memory, and its results.  The operations inside another come
            before it.
        is_wide: Whether to compute in float64 what is bfloat16 or float32
            otherwise.  The inputs and parameters have to be given so.

    Returns:
        What the function returns, as a list.

    Raises:
        ValueError: An operation cannot run, or gives another shape or dtype
            than its type says.  The message names it and those around it.
    """
    with torch.no_grad():
        return _native.run_module(
            module, inputs, parameter, dtypes, seen, is_wide
        )


def interpret_kernel(module, kernel, given, wanted, parameter, dtypes):
    """Runs one kernel of ``module`` alone, on the CPU.

    Args:
        module: The module.
        kernel: The kernel's name in it.
        given: By name, the values that the kernel reads from around it: whole
            buffers or parts of them.  Its parameters need not be among them.
        wanted: The names of the values asked for: results of the kernel, or
            buffers and parts of them that it writes.
        parameter: As ``interpret`` takes it.
        dtypes: As ``interpret`` takes it.

    Returns:
        What is asked for, as the kernel leaves it.  A buffer that is given
        whole is written in place, a state of the model is not.
    """
    with torch.no_grad():
        return _native.run_kernel(
            module, kernel, given, wanted, parameter, dtypes
        )


# What a model library adds to PyTorch's ops, and the form that writes into
# ``out``.  It registers them when it is imported, which may be later.  They run
# on the CPU.
_LIBRARY_OPS = {
    "transformers::grouped_mm_fallback("
    "Tensor input, Tensor weight, Tensor offs) -> Tensor": (
        "transformers::grouped_mm_fallback.out(Tensor input, Tensor weight, "
        "Tensor offs, *, Tensor(a!) out) -> Tensor(a!)"
    ),
}


def _schemas():
    """Yields the schema of each op of the list but ours; that of its ``out``
    overload, None for an op that gives no tensor or writes one; whether it
    takes random numbers; whether it computes element by element; and whether
    it computes at all."""
    for op in sorted(accepted_ops(), key=str):
        if str(op).removesuffix(".default") in _native.COPIES:
            continue
        returns = op._schema.returns
        out = None
        if not any(r.alias_info and r.alias_info.is_write for r in returns):
            overload = _out_overload(op)
            out = _with_out(op) if overload is None else str(overload._schema)
        random = torch.Tag.nondeterministic_seeded in op.tags
        yield (
            _schema(op),
            out,
            random,
            op in elementwise_ops(),
            is_compute_op(Record(target=op)),
        )
    for schema, out in _LIBRARY_OPS.items():
        yield schema, out, False, False, True


def _schema(op):
    """The schema of ``op``, without the dtype of the result that a
    ``quantized_ops`` one takes: the type of the result tells it."""
    schema = str(op._schema)
    if op.namespace == "quantized_ops":
        schema = re.sub(rf", [\w?]+ {_native.OUT_DTYPE}=None", "", schema)
        # Nothing may be left that is given by name alone.
        schema = schema.replace(", *)", ")")
    return schema


def _out_overload(op):
    """The overload of ``op`` that writes into ``out``; for an op that gives a
    view, that of its copying form.  None if PyTorch has none."""
    schema = op._schema
    namespace, name = schema.name.split("::")
    if any(r.alias_info for r in schema.returns):
        name += "_copy"
    packet = getattr(getattr(torch.ops, namespace), name, None)
    if packet is None:
        return None
    given = [(a.name, str(a.type)) for a in schema.arguments]
    untold = [(name, typ) for name, typ in given if name not in _TOLD_BY_OUT]
    found = {}
    for overload in packet.overloads():
        overload = getattr(packet, overload)
        taken, writes = [], False
        for a in overload._schema.arguments:
            if a.alias_info and a.alias_info.is_write:
                writes = True
            else:
                taken.append((a.name, str(a.type)))
        if writes and taken in (given, untold):
            found[len(taken)] = overload
    return found[max(found)] if found else None


def _with_out(op):
    """The schema of the ``out`` overload PyTorch would give ``op``, which has
    none: ``*, Tensor(a!) out``, or ``out0``, ``out1`` for two results."""
    schema = op._schema
    if any(str(r.type) != "Tensor" for r in schema.returns):
        return None
    several = len(schema.returns) > 1
    outs = [f"Tensor({letter}!)" for letter in "abcdef"[: len(schema.returns)]]
    added = [f"{o} out{i if several else ''}" for i, o in enumerate(outs)]
    name, arguments = _schema(op).split("(", 1)
    if "*, " not in arguments:
        added.insert(0, "*")
    arguments = arguments.rsplit(") -> ", 1)[0]
    name += "_out" if schema.overload_name else ".out"
    return f"{name}({arguments}, {', '.join(added)}) -> ({', '.join(outs)})"


_native.load_ops(list(_schemas()))
