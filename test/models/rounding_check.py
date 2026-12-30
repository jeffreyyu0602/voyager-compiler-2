"""Is a difference that the CI finds rounding, or a fault of the compiler?

    python test/models/rounding_check.py RUN LABEL

compiles entry ``LABEL`` of the CI run in folder ``RUN`` again, from this tree,
and has ``--debug`` run each of its programs as converted and as compiled with
float64 in the place of bfloat16 and float32.  For each output and each state it
prints the score of the compiled program (``grade_output``, the measure of the
CI):

    prefill output 0: 0.0021 in 64 bits

A right program gives 0, or nearly so: then the difference is rounding.  Else
the compiled program computes something else.

What the compiler computed ahead of time, a constant, a table or the one scale
of two, it rounded.  The compiled program runs on the same numbers in 64 bits,
computed again by the ops that the compiler kept for them.  One that it stores
wrongly does not show in the score then.  So each that is off by more than one
rounding is printed, and ``--stored_constants`` leaves all as they are stored:
that score says what they cost.

What else the compiler rounds or leaves unrounded by a rule of its own is so on
both sides:

- the newest tokens of a cache, which are quantized once they fill a block, and
  what they are multiplied with;
- the weight ``sqrt(n / N)`` of a norm whose row is padded, and the one scale
  that a 2-bit cache keeps in the place of two: neither is rounded here.

More than 0 is left, though nothing is wrong, in these cases:

- A flash attention on block-scaled codes quantizes ``exp(score - largest score
  so far)`` and divides by the row's sum at the end; the converted graph
  quantizes the finished probabilities.
- An attention too small for the array does not quantize its probabilities.
- If a conv or a GEMM is split over its input channels and its result is rounded
  to a quantized dtype (INT8's int24), each part is rounded.
- An outlier quantize has room for so many outliers in each tile.
- A quantize that stands for those of several cuts has its scales in 16 bits,
  where each of them had a number in float32.

What it cannot see:

- a value that the program holds in too few bits, as all have 64 here;
- an op that the chip computes in another way than PyTorch, which computes it on
  both sides: a number that the instruction has in 16 bits, or a quotient by a
  tensor, whose reciprocal the unit approximates;
- a state in another format, but for what reads it;
- what comes behind the loop nests: addresses, the emitted files, the toolchain.

A constant behind a cast to an integer, such as a bucket of T5, can fall on the
other side of a border in 64 bits.  It is printed as off, and is right.
"""

import argparse
import contextlib
import copy
import functools
import json
import math
import sys
import tempfile
from pathlib import Path
from unittest import mock

import torch
from torch.utils._pytree import tree_flatten, tree_map
from torch.utils.weak import WeakTensorKeyDictionary

from voyager_compiler import _native
from voyager_compiler.codegen.ir.compiled import COMPILED, Compiled
from voyager_compiler.codegen.ir.interpreter import only_rounds
from voyager_compiler.codegen.node_info import op_name
from voyager_compiler.codegen.transform import quant_folding, rewrites
from voyager_compiler.ops import layout
from voyager_compiler.ops.quantized import _dequantize_mx
from voyager_compiler.program import GRADIENT, UPDATE, Program
from voyager_compiler.shape_prop import (
    FULL_PRECISION_STATE,
    fetch_attr,
    share_state,
)

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import compile_model

_COMPILE = Program.compile
_FOLD_REENCODE = quant_folding._fold_reencode
# float16 stays, as in the compiled program: only an op of the CPU takes it.
_NARROW = (torch.bfloat16, torch.float32)
# The stages whose compiled program has run.
_RAN_COMPILED = set()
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
# The rows of tables and the scales that ``transform()`` made: as stored, and in
# 64 bits.
_MADE = []
# The ``GraphModule.meta`` key of the constants that are held in 64 bits.
_EXACT = "exact_constants"
_ROWS_AT = rewrites._FreeInteger.rows_at
_JOINED_SCALE = quant_folding._qparams_in_input_layout


def _widened(value):
    """A float tensor, or the dtype of one, in 64 bits; anything else as it
    is."""
    if isinstance(value, torch.Tensor):
        return value.double() if value.dtype in _NARROW else value
    is_narrow = isinstance(value, torch.dtype) and value in _NARROW
    return torch.float64 if is_narrow else value


def _in_64_bits(constant, graph):
    """What the compiler computed ahead of time for ``constant``, a
    ``get_attr`` of ``graph``, in 64 bits: by the ops that it kept
    (``meta["producer"]``), or as noted in ``_MADE``.  None for any other
    buffer."""
    stored = fetch_attr(graph, constant.target)
    if producer := constant.meta.get("producer"):
        return Wide(producer).run()
    # A long table is made in pieces.
    pieces = stored.split(rewrites.ROWS_AT_ONCE) if stored.dim() else [stored]
    exact = [
        next((exact for own, exact in _MADE if torch.equal(own, piece)), None)
        for piece in pieces
    ]
    if any(own is None for own in exact):
        return None
    return torch.cat(exact) if stored.dim() else exact[0]


def _rows_in_64_bits(free, node, values):
    """``_FreeInteger.rows_at``, the rows of a table, noted in ``_MADE``."""
    rows = _ROWS_AT(free, node, values)

    def constant(own):
        exact = _in_64_bits(own, free.model)
        return _widened(free.constant(own) if exact is None else exact)

    def run_op(target, args, kwargs):
        args, kwargs = tree_map(_widened, (args, kwargs))
        return tree_map(_widened, target(*args, **kwargs))

    wide = copy.copy(free)
    wide.constant = constant
    with mock.patch.object(rewrites, "run_op", run_op):
        _MADE.append((rows, _ROWS_AT(wide, node, values)))
    return rows


def _joined_scale_in_64_bits(*args):
    """``_qparams_in_input_layout``, whose one scale stands for that of a
    dequantize and of the quantize behind it, noted in ``_MADE``."""

    def fetch_wide(*own):
        return _widened(fetch_attr(*own))

    joined = _JOINED_SCALE(*args)
    with mock.patch.object(quant_folding, "fetch_attr", fetch_wide):
        exact = _JOINED_SCALE(*args)
    if joined is not None and exact is not None:
        _MADE.append((joined[0]["scale"], exact[0]["scale"]))
    return joined


@torch.no_grad()
def _unround_constants(graph):
    """Has a compiled graph hold in 64 bits what the compiler computed ahead of
    time and rounded.  Prints each such constant that is off by more than one
    rounding, in steps of its dtype."""
    for constant in graph.graph.find_nodes(op="get_attr"):
        stored = fetch_attr(graph, constant.target)
        if not isinstance(stored, torch.Tensor) or stored.dtype not in _NARROW:
            continue
        exact = _in_64_bits(constant, graph)
        if exact is None:
            continue
        # The compiler stores what is too large as the largest number.
        largest = torch.finfo(stored.dtype).max
        rounded = exact.clamp(-largest, largest).to(stored.dtype).double()
        off = (stored.double().clamp(-largest, largest) - rounded).abs()
        size = exact.square().mean().sqrt().clamp(min=exact.abs())
        steps = (off / size / torch.finfo(stored.dtype).eps).nan_to_num().max()
        if steps > 1:
            print(f"{constant.target} is off by {steps:.3g} steps")
        stored.data = exact.contiguous()
        graph.meta.setdefault(_EXACT, set()).add(constant.target)


def _read_exact(graph):
    """What ``Compiled.run`` calls behind each op (``seen``).  A constant whose
    elements are all equal is a number in the program, which the compile read
    when it was still rounded: it gets its value in 64 bits."""
    exact = graph.meta.get(_EXACT, ())

    def seen(_, op, arguments, results):
        if op == "get_attr" and arguments["target"] in exact:
            results[0].copy_(fetch_attr(graph, arguments["target"]))

    return seen if exact else None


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
    """Runs a graph, compiled or not, in 64 bits.  What it writes into a tensor
    of fewer bits is rounded."""

    def __init__(self, graph):
        super().__init__(graph)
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
        self._current = node
        return super().run_node(node)

    def call_function(self, target, args, kwargs):
        if getattr(target, "__func__", None) is Compiled.run:
            seen = _read_exact(target.__self__._model)
            return target(*args, seen=seen, is_wide=True)
        is_op = isinstance(target, torch._ops.OpOverload)
        if not is_op:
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
            return Wide(module).run(*args)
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


def _run_wide(program, name, *args, keeps_stored=False, **kwargs):
    """``Program.run`` in 64 bits; with ``keeps_stored`` on the constants as the
    compiled program stores them."""
    if not program.transformed:
        share_state(list(program.graphs.values()))
    graph, args = program.graph_to_run(name, args, kwargs)
    _exact_row_factors(graph)
    if COMPILED in graph.meta:
        # The nodes of a compiled graph are still those of ``transform()``.
        if not keeps_stored:
            _unround_constants(graph)
        graph = graph.meta[COMPILED].as_module()
        _RAN_COMPILED.add(name)
    values, _ = tree_flatten((args, kwargs))
    if name in (GRADIENT, UPDATE):
        # Copies, in which a training's stage leaves what the next one reads.
        for tensor in values:
            tensor.data = _widened(tensor.data)
    # Of all stages: one may only read what another one writes.
    with torch.no_grad(), _widened_state(program.state().values()):
        outputs = Wide(graph).run(*values)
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
    parser.add_argument(
        "--stored_constants",
        action="store_true",
        help="Leave the constants rounded, as the compiled program stores "
        "them: the scores then say what their rounding costs.",
    )
    args = parser.parse_args()
    entries = json.loads((args.run / "results.json").read_text())
    flags = entries[args.label]["argv"][2:]
    run = functools.partialmethod(_run_wide, keeps_stored=args.stored_constants)
    with (
        tempfile.TemporaryDirectory() as folder,
        mock.patch.object(Program, "run", run),
        mock.patch.object(rewrites._FreeInteger, "rows_at", _rows_in_64_bits),
        mock.patch.object(quant_folding, "_fold_reencode", _fold_unrounded),
        mock.patch.object(
            quant_folding, "_qparams_in_input_layout", _joined_scale_in_64_bits
        ),
        mock.patch.object(Program, "compile", _compile_unchecked),
        mock.patch.object(compile_model, "check_kernels", lambda _: 0),
    ):
        flags[flags.index("--model_output_dir") + 1] = folder
        compiled, _ = compile_model.main(flags)
    if missing := compiled.lowered.keys() - _RAN_COMPILED:
        raise RuntimeError(f"no compiled program has run for {missing}")
    rows = compile_model.compare_results(
        compiled.reference, compiled.lowered, compiled.output_gradings
    )
    for name, what, result, detail in rows:
        score = detail if result is None else f"{result.score:.3g} in 64 bits"
        print(f"{name} {what}: {score}")


if __name__ == "__main__":
    main()
