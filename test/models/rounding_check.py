"""Is a difference that the CI finds rounding, or a fault of the compiler?

    python test/models/rounding_check.py RUN LABEL

compiles entry ``LABEL`` of the CI run in folder ``RUN`` again, from this tree,
and has ``--debug`` run each of its programs as converted and as compiled with
float64 in the place of bfloat16 and float32.  For each output and each state it
prints the score of the compiled program (``grade_output``, the measure of the
CI):

    prefill output 0: 0.0021 in 64 bits

A right program gives 0, or nearly so: then the difference is rounding.  Else
the compiled program computes something else.  What the compiler rounds or
leaves unrounded by a rule of its own is so on both sides:

- a constant that it stores in 16 bits.  One that it stores wrongly still shows,
  since the converted graph has the model's own, rounded once;
- the newest tokens of a cache, which are quantized once they fill a block, and
  what they are multiplied with;
- the weight ``sqrt(n / N)`` of a norm whose row is padded, and the one scale
  that a 2-bit cache keeps in the place of two: neither is rounded here.

More than 0 is left, though nothing is wrong, in these cases:

- A flash attention with quantized probabilities (MXINT8) quantizes them by the
  largest score so far, not by that of the whole row.
- If a conv or a GEMM is split over its input channels and its result is rounded
  to a quantized dtype (INT8's int24), each part is rounded.
- An outlier quantize has room for so many outliers in each tile.
- What comes of parameters alone, as a detector's first queries, is computed
  ahead of time, in the model's dtypes.
- What the model writes into zeros of its own is rounded there.
- An attention too small for the array does not quantize its probabilities.
"""

import argparse
import contextlib
import functools
import json
import math
import sys
import tempfile
from pathlib import Path
from unittest import mock

import torch
from torch.fx.node import map_arg
from torch.utils._pytree import tree_flatten, tree_map
from torch.utils.weak import WeakTensorKeyDictionary

from voyager_compiler import _native
from voyager_compiler.codegen.ir.compiled import Compiled
from voyager_compiler.codegen.ir.interpreter import only_rounds
from voyager_compiler.codegen.node_info import op_name
from voyager_compiler.codegen.transform import quant_folding
from voyager_compiler.ops import layout
from voyager_compiler.ops.quantized import _dequantize_mx
from voyager_compiler.program import Program
from voyager_compiler.shape_prop import (
    FULL_PRECISION_STATE,
    share_state,
)

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import compile_model

_COMPILE = Program.compile
_FOLD_REENCODE = quant_folding._fold_reencode
_NARROW = (torch.bfloat16, torch.float16, torch.float32)
# A size, and what is set to zero, are known whatever the tensor holds.
_KNOWN = (torch.ops.aten.sym_size.int, torch.ops.aten.zero_.default)
# What the last stage left in each state: rounded, and in 64 bits.
_LEFT = WeakTensorKeyDictionary()
_CACHE_WRITES = (torch.ops.aten.index_copy_.default,)
_QUANTIZE_MX = torch.ops.quantized_ops.quantize_mx.default
_MATMUL_MX = torch.ops.quantized_ops.matmul_mx.default
_SDPA_MX = torch.ops.quantized_ops.sdpa_mx.default
_RELAYOUTS = ("view", "reshape", "unsqueeze", "expand", "transpose", "permute")
# The dim of a cache that counts its tokens.
_POSITION = 2
# Where an attention takes its mask, behind query, key and value.
_MASK = 3
_ANGLE_OPS = (torch.ops.aten.sin.default, torch.ops.aten.cos.default)


def _widened(value):
    """A float tensor, or the dtype of one, in 64 bits; anything else as it
    is."""
    if isinstance(value, torch.Tensor):
        return value.double() if value.dtype in _NARROW else value
    is_narrow = isinstance(value, torch.dtype) and value in _NARROW
    return torch.float64 if is_narrow else value


def _stored(constant):
    """A float32 tensor in 16 bits, as the compiled program stores it; any
    other constant as it is."""
    is_tensor = isinstance(constant, torch.Tensor) and constant.dim()
    if not is_tensor or constant.dtype != torch.float32:
        return constant
    rounded = constant.bfloat16()
    largest = torch.finfo(torch.bfloat16).max
    return torch.where(
        constant.isfinite(), rounded.clamp(-largest, largest), rounded
    )


def _cache_write(quantize):
    """The write into a cache that ``quantize`` reads through views, or None."""
    node = quantize.args[0]
    while node.target not in _CACHE_WRITES:
        if op_name(node) not in _RELAYOUTS:
            return None
        node = node.args[0]
    return node


def _exact_row_factors(graph):
    """Has the weight ``sqrt(n / N)`` of each norm whose row of ``n`` elements
    is padded to ``N`` in 64 bits.  The compiler makes this number
    (``pad_rms_norm_row``), and rounded to bfloat16 it is off by up to 0.2 %."""
    for name, weight in graph.named_buffers():
        if "norm" not in name or "padded" not in name:
            continue
        is_own = weight != 0
        factor = math.sqrt(is_own.double().mean())
        if weight[is_own].sub(factor).abs().le(factor / 256).all():
            weight.data = is_own.double() * factor


def _grouped_mm(input, weight, ends, *_, **__):
    """``_grouped_mm``, which PyTorch does not have in 64 bits.

    Args:
        input: The rows of all groups, or, with their columns in the second
            dim, those that a gradient of the weights adds up.
        weight: A matrix for each group, or one row for each column of
            ``input``.
        ends: Where each group ends.
    """
    ends = ends.tolist()
    groups = [slice(*own) for own in zip([0, *ends], ends)]
    if weight.dim() == 2:
        return torch.stack([input[:, own] @ weight[own] for own in groups])
    output = input.new_zeros(len(input), weight.shape[-1])
    for own, matrix in zip(groups, weight):
        output[own] = input[own] @ matrix
    return output


def _grouped_mm_mx(*args, **kwargs):
    """``grouped_mm_mx``, whose GEMMs of decoded operands are such ones too."""
    with mock.patch.object(
        layout,
        "_summed_in_float32",
        lambda _, tensors, ends, dtype: _grouped_mm(*tensors, *ends).to(dtype),
    ):
        return torch.ops.quantized_ops.grouped_mm_mx(*args, **kwargs)


_IN_64_BITS = {
    torch.ops.aten._grouped_mm.default: _grouped_mm,
    torch.ops.quantized_ops.grouped_mm.default: _grouped_mm,
    torch.ops.quantized_ops.grouped_mm_mx.default: _grouped_mm_mx,
}


class Wide(torch.fx.Interpreter):
    """Runs a graph, compiled or not, in 64 bits, but what ``transform()``
    computes ahead of time, in the model's dtypes: what comes of constants, of
    sizes and of a single integer, such as the position of a decode step.  What
    it writes into a tensor of fewer bits is rounded.

    Args:
        graph: The graph module.
        state: The tensors that a program can write, which are no constants.
        has_float32: Whether the compiled program computes in float32.  Else a
            constant is stored in 16 bits, but for the angle of a sine.
    """

    def __init__(self, graph, state=(), has_float32=True):
        super().__init__(graph)
        self._state = {id(tensor) for tensor in state}
        self._has_float32 = has_float32
        self._constants, self._angles = set(), set()
        for node in reversed(graph.graph.nodes):
            leads_to_sines = node.users and self._angles.issuperset(node.users)
            if node.target in _ANGLE_OPS or leads_to_sines:
                self._angles.add(node)
        self._current = None
        # By node: the tokens that it writes, and what it quantizes.
        self._tokens, self._unquantized = {}, {}
        # By the write of a cache whose tokens a reader quantizes in blocks,
        # the size of these.
        self._blocks = {}
        for node in graph.graph.find_nodes(
            op="call_function", target=_QUANTIZE_MX
        ):
            write = _cache_write(node)
            if write is None or write.args[0].target in graph.meta.get(
                FULL_PRECISION_STATE, ()
            ):
                continue
            shape = node.args[0].meta["val"].shape
            axis = shape.index(write.meta["val"].shape[_POSITION])
            if axis in [own % len(shape) for own in node.args[2]]:
                self._blocks[write] = node.args[3]

    def run_node(self, node):
        # Tokens are single integers in a decode, too: what a table holds for
        # one is no constant.
        if node.target in _KNOWN or (
            node.op == "call_function"
            and node.target is not torch.ops.aten.embedding.default
            and self._constants.issuperset(node.all_input_nodes)
        ):
            self._constants.add(node)
        self._current = node
        result = super().run_node(node)
        if node.op in ("get_attr", "placeholder") and self._is_known(result):
            self._constants.add(node)
        return result

    def _is_known(self, value):
        """Whether ``value``, a buffer or an input, is a constant or a single
        integer."""
        if not isinstance(value, torch.Tensor):
            return False
        is_integer = value.numel() == 1 and not value.is_floating_point()
        is_constant = self._current.op == "get_attr"
        return is_integer or is_constant and id(value) not in self._state

    def fetch_args_kwargs_from_env(self, node):
        if self._has_float32 or node in self._constants | self._angles:
            return super().fetch_args_kwargs_from_env(node)

        def read(source):
            value = self.env[source]
            return _stored(value) if source in self._constants else value

        return map_arg(node.args, read), map_arg(node.kwargs, read)

    def call_function(self, target, args, kwargs):
        if getattr(target, "__func__", None) is Compiled.run:
            return target(*args, is_wide=True)
        is_op = isinstance(target, torch._ops.OpOverload)
        if not is_op or self._current in self._constants:
            return super().call_function(target, args, kwargs)
        given, named = tree_map(_widened, (args, kwargs))
        if target in _CACHE_WRITES:
            self._tokens[self._current] = args[2]
        if target is _QUANTIZE_MX:
            self._unquantized[self._current] = given[0]
        if target is _SDPA_MX and len(args) == _MASK + 1:
            given = self._with_open_block(given)
        if target.namespace != "aten":
            given = [None if only_rounds(arg) else arg for arg in given]
        schema = target._schema
        if _native.OUT_DTYPE in [own.name for own in schema.arguments]:
            named = {**named, _native.OUT_DTYPE: torch.float64}
        compute = _IN_64_BITS.get(target, target)
        if target is _MATMUL_MX:
            compute = self._matmul_mx
        results = compute(*given, **named)
        if schema.is_mutable:
            for own, wide in zip(args, given):
                if own is not wide and isinstance(own, torch.Tensor):
                    own.copy_(wide)
        return tree_map(_widened, results)

    def _open_block(self, count):
        """What the attention, or the GEMM of one, at hand quantizes of its
        first ``count`` operands, and where the open block of the cache starts
        that the last one reads.  Until that block is full, the compiled
        program quantizes neither its tokens nor what it multiplies them with
        (``split_token_blocked_caches``).

        Returns:
            ``(tensors, start, length)``, ``length`` that of the cache, or None
            if it is not kept so.
        """
        quantizes = [
            source
            for codes in self._current.args[:count]
            for source in codes.args[:1]
            if getattr(source, "target", None) is _QUANTIZE_MX
        ]
        write = _cache_write(quantizes[-1]) if len(quantizes) == count else None
        if write not in self._blocks:
            return None
        tokens, block = self._tokens[write], self._blocks[write]
        if tokens.numel() >= block:
            return None
        start = int(tokens.min()) // block * block
        length = write.meta["val"].shape[_POSITION]
        return [self._unquantized[own] for own in quantizes], start, length

    def _with_open_block(self, given):
        """The operands of an attention, those of the open block apart."""
        read = self._open_block(_MASK)
        if read is None:
            return given
        (query, key, value), start, _ = read
        mask = given[_MASK]
        if mask is None:
            mask = torch.ones(key.shape[-2], dtype=torch.bool)
        closed = torch.arange(mask.shape[-1]) < start
        hidden = False if mask.dtype == torch.bool else -torch.inf
        return [
            *given[:_MASK],
            mask.masked_fill(~closed, hidden),
            0.0,
            False,
            query,
            key[..., start:, :],
            value[..., start:, :],
            mask[..., start:],
        ]

    def _matmul_mx(self, *given, **named):
        """``matmul_mx``, with the open block apart if it is one of an
        attention's two."""
        read = self._open_block(2)
        product = torch.ops.quantized_ops.matmul_mx
        if read is None:
            return product(*given, **named)
        (left, right), start, length = read
        if left.shape[-1] != length:
            # Scores, which have a column for each token.
            closed = product(*given, **named)[..., :start]
            return torch.cat([closed, left @ right[..., start:]], dim=-1)
        block = named["block_size"]
        shares, values = (
            _dequantize_mx(
                codes, named[f"{name}_scale"], named.get(f"{name}_code"), block
            )
            for codes, name in zip(given, ("input", "weight"))
        )
        closed = shares[..., :start] @ values[..., :start, :]
        return closed + left[..., start:] @ right[..., start:, :]

    def call_module(self, target, args, kwargs):
        module = self.fetch_attr(target)
        if isinstance(module, torch.fx.GraphModule):
            return Wide(module, (), self._has_float32).run(*args)
        return super().call_module(target, args, kwargs)


@contextlib.contextmanager
def _widened_state(state):
    """Has a stage hold ``state`` in 64 bits, and the next one go on from it
    as it was before it was rounded, unless it is another one by then.  A graph
    can give the buffer as an output, or what is written there."""
    held = [t for t in state if t.dtype in _NARROW]
    narrow = [tensor.data for tensor in held]
    for tensor in held:
        rounded, wide = _LEFT.get(tensor, (None, None))
        goes_on = rounded is not None and torch.equal(rounded, tensor.data)
        tensor.data = wide if goes_on else tensor.data.double()
    try:
        yield
    finally:
        for tensor, own in zip(held, narrow):
            wide = tensor.data
            tensor.data = own.copy_(wide)
            _LEFT[tensor] = (own.clone(), wide.clone())


def _run_wide(program, name, *args, has_float32, **kwargs):
    """``Program.run`` in 64 bits."""
    if not program.transformed:
        share_state(list(program.graphs.values()))
    graph, args = program.graph_to_run(name, args, kwargs)
    _exact_row_factors(graph)
    values, _ = tree_flatten((args, kwargs))
    # Of all stages: one may only read what another one writes.
    state = program.state().values()
    with torch.no_grad(), _widened_state(state):
        outputs = Wide(graph, state, has_float32).run(*values)
        return tree_map(
            lambda v: v.clone() if isinstance(v, torch.Tensor) else v, outputs
        )


def _compile_unchecked(program, *args, **kwargs):
    """``Program.compile`` without the check of each kernel, which the CI has
    made and which can take an hour in 64 bits."""
    return _COMPILE(program, *args, **{**kwargs, "check_kernels": False})


def _fold_unrounded(model, fold, *args):
    """``_fold_reencode`` without the rounding of the one scale that a 2-bit
    cache keeps in the place of two."""
    fold.scale_qmap = None
    _FOLD_REENCODE(model, fold, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="the folder of a CI run")
    parser.add_argument("label", help="an entry of it")
    args = parser.parse_args()
    entries = json.loads((args.run / "results.json").read_text())
    flags = entries[args.label]["argv"][2:]
    has_float32 = "--remove_fp32_casts" not in flags
    run = functools.partialmethod(_run_wide, has_float32=has_float32)
    with (
        tempfile.TemporaryDirectory() as folder,
        mock.patch.object(Program, "run", run),
        mock.patch.object(quant_folding, "_fold_reencode", _fold_unrounded),
        mock.patch.object(Program, "compile", _compile_unchecked),
        mock.patch.object(compile_model, "check_kernels", lambda _: 0),
    ):
        flags[flags.index("--model_output_dir") + 1] = folder
        compiled, _ = compile_model.main(flags)
    rows = compile_model.compare_results(
        compiled.reference, compiled.lowered, compiled.output_gradings
    )
    for name, what, result, detail in rows:
        score = detail if result is None else f"{result.score:.3g} in 64 bits"
        print(f"{name} {what}: {score}")


if __name__ == "__main__":
    main()
