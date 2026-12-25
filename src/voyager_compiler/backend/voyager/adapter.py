"""Between the FX graph and the Rust module: a candidate kernel and its plan,
then the grouped graph and the compiled program."""

import functools
import hashlib
import itertools
import logging
import math
import operator
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as Record
from typing import Optional, Tuple

import torch
from torch._prims_common import (
    ELEMENTWISE_TYPE_PROMOTION_KIND,
    elementwise_dtypes,
)
from torch.fx import Graph, Node

from voyager_compiler import _native
from voyager_compiler.backend.voyager.interpreter import (
    Compiled,
    torch_argument,
)
from voyager_compiler.codegen.bufferize import kernel_key, nest_key
from voyager_compiler.codegen.bufferize.utils import (
    collect_codebook_nodes,
    free_name,
    graph_sites,
)
from voyager_compiler.codegen.node_info import (
    CAST_OPS,
    PERMUTE_OP_NAMES,
    get_anchor_node,
    get_dtype_width,
    is_aliasing_op,
    is_compute_op,
    is_data_move,
    is_float_cast,
    is_fully_connected,
    is_kernel_node,
    is_nop,
    is_pooling,
    is_relayout_op,
    is_scalar_work,
    kernel_inputs,
    op_name,
    operand_kwargs,
    produces_tensor,
    reduced_dims,
)
from voyager_compiler.codegen.tiling import (
    HOST_UNIT,
    LINKED_RESULTS_META,
    Cost,
    FusionGroup,
    InputSpec,
    OpUnit,
    OutputSpec,
    Placement,
    ScratchSpec,
    Window,
    kernel_buffers,
    read_kernel,
)
from voyager_compiler.codegen.tiling.pass_planner import PassGraph
from voyager_compiler.codegen.tiling.runtime_model import (
    CannotFuse,
    GridTiling,
    MappingPoint,
    TileResult,
)
from voyager_compiler.codegen.voyager_ir_pb2 import Model
from voyager_compiler.hardware_config import (
    float_accumulator,
    integer_accumulation,
)
from voyager_compiler.ops import is_conv2d, is_gemm_op
from voyager_compiler.quantization import parse_dtype
from voyager_compiler.shape_prop import constant_value, get_arg_value

logger = logging.getLogger(__name__)

_SPMM_CSR = torch.ops.quantized_ops.spmm_csr.default

_DEQUANTIZES = (
    torch.ops.quantized_ops.dequantize.default,
    torch.ops.quantized_ops.dequantize_mx.default,
)

_FLASH_ATTENTIONS = (
    torch.ops.aten.scaled_dot_product_attention.default,
    torch.ops.quantized_ops.sdpa_mx.default,
)

# The operands of a split cache's residual, by their place.
_RESIDUALS = {6: "query_residual", 7: "key_residual", 8: "value_residual"}

_OWN_PLANNER_OPS = (
    *_FLASH_ATTENTIONS,
    torch.ops.quantized_ops.quantize_mx_outlier.default,
    _SPMM_CSR,
)

_CLONE = torch.ops.aten.clone.default

_ARANGE = torch.ops.aten.arange.start_step

_FULL = torch.ops.aten.full.default

_MODEL_OP_NAMESPACES = ("aten", "quantized_ops")


def fusion_groups(graph: Graph, config) -> Tuple[FusionGroup, ...]:
    accumulation = integer_accumulation(config.accumulation_dtype)
    groups = []
    for op in graph.nodes:
        for operand in op.all_input_nodes:
            views = []
            while is_nop(operand) and operand.all_input_nodes:
                views.insert(0, operand)
                operand = operand.all_input_nodes[0]
            if (
                accumulation is not None
                and is_gemm_op(operand)
                and (operand.meta.get("dtype") == accumulation)
            ):
                groups.append(FusionGroup((operand, *views, op)))
        if (
            op.target in _DEQUANTIZES
            and _reads_codes(op, config)
            and _undecodable_codes(op, config)
        ):
            path = _decoding_path(op)
            if path is not None:
                groups.append(FusionGroup(tuple(path)))
    return tuple(groups)


def _undecodable_codes(op: Node, config) -> bool:
    return not native_backend(config).fetches(op.args[0].meta["dtype"])


def _decoding_path(op: Node) -> Optional[list]:
    order = {node: i for i, node in enumerate(op.graph.nodes)}
    found, pending = (None, [[op, user] for user in op.users])
    while pending:
        path = pending.pop()
        user = path[-1]
        if is_relayout_op(user) or is_data_move(user):
            pending.extend((path + [reader] for reader in user.users))
        elif is_gemm_op(user) and (
            found is None or order[user] < order[found[-1]]
        ):
            found = path
    return found


def _computed_dtypes(op: Node) -> list:
    operands = [_value(n) for n in op.all_input_nodes]
    operands = [value for value in operands if value is not None]
    computed = []
    if operands:
        _, promoted = elementwise_dtypes(
            *operands,
            type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
        )
        computed.append(promoted)
    result = getattr(op, "value", None)
    if result is None:
        result = op.meta.get("val")
    results = result if isinstance(result, (tuple, list)) else [result]
    computed += [
        r.dtype
        for r in results
        if isinstance(r, torch.Tensor) and r.dtype.is_floating_point
    ]
    return computed


def _matrix_input_name(op: Node, position: int) -> str:
    operand = get_arg_value(op, position, _RESIDUALS.get(position))
    code = op.kwargs.get(operand_kwargs(op, position)[1])
    stored = operand.meta.get("dtype")
    if code is None or not isinstance(stored, str):
        return _dtype_name(operand)
    index_bits = parse_dtype(stored).bits
    entry = code.meta.get("dtype")
    if isinstance(entry, str):
        return f"lut{index_bits}_to_{entry}"
    if _value(code) is None:
        raise ValueError(
            f"{op.name}: code table {code.name} of {operand.name} names no entry dtype and holds no tensor"
        )
    return f"lut{index_bits}"


def _reads_codes(op: Node, config) -> bool:
    dtype = op.args[0].meta.get("dtype")
    return isinstance(dtype, str) and dtype != config.accumulation_dtype


def _dtype_name(node: Node) -> str:
    dtype = node.meta.get("dtype")
    if isinstance(dtype, str):
        return dtype
    return str(_value(node).dtype).removeprefix("torch.")


def _value(node):
    if not isinstance(node, Node):
        return None
    value = getattr(node, "value", None)
    if not isinstance(value, torch.Tensor):
        value = node.meta.get("val")
    return value if isinstance(value, torch.Tensor) else None


_RENAME_OPS = frozenset(
    {"view", "reshape", "squeeze", "unsqueeze", "clone", "expand", "as_strided"}
)

REDUCER_OPS = frozenset(_native.REDUCER_OPS)


def _reduction_row(op):
    value = op.args[0]
    while (
        isinstance(value, Node)
        and len(value.users) == 1
        and (op_name(value) in _RENAME_OPS)
    ):
        value = value.args[0]
    if not isinstance(value, Node) or len(value.users) != 1:
        return None
    if op_name(value) not in REDUCER_OPS:
        return None
    kernel = read_kernel(value)
    (reduction,) = kernel.ops
    source = kernel.shapes[reduction.args[0]]
    rank = len(source)
    dims = reduced_dims(reduction, rank)
    if dims != list(range(rank - len(dims), rank)):
        return None
    return math.prod(source[d] for d in dims)


VECTOR_UNIT = "vector"
_VIRTUAL_OPS = (
    _RENAME_OPS
    | set(PERMUTE_OP_NAMES)
    | set(_native.EXPANDED_OPS)
    | REDUCER_OPS
)


@functools.lru_cache(maxsize=16)
def native_backend(config):
    return _native.VoyagerBackend(config)


def _dtype(dtype):
    return str(dtype).removeprefix("torch.")


def _operand_facts(op, position, config):
    """An operand of a product or of a flash attention, as
    ``MatrixOperand`` (``units.rs``) reads it; ``None`` when ``op`` has
    none there."""
    n = get_arg_value(op, position, _RESIDUALS.get(position))
    if not isinstance(n, Node):
        return None
    if _value(n) is None:
        raise ValueError(f"{op.name} input {n.name} holds no tensor")
    return Record(
        name=n.name,
        dtype=_dtype(_value(n).dtype),
        stored=(
            _matrix_input_name(op, position)
            if isinstance(n.meta.get("dtype"), str)
            else None
        ),
        decoded=n.target in _DEQUANTIZES and _reads_codes(n, config),
    )


def attention_refusal(node, scores_dtype, config):
    """Why no unit computes some step of flash attention ``node``, whose
    scores are kept in ``scores_dtype``; ``None`` when one does each."""
    operands = [_operand_facts(node, p, config) for p in (0, 1, 2, *_RESIDUALS)]
    return native_backend(config).attention_refusal(
        node.name,
        _dtype(scores_dtype),
        operands,
        node.target is torch.ops.quantized_ops.sdpa_mx.default,
    )


def _matrix_facts(op, config, rows):
    dtype = _value(op).dtype
    accumulator = (
        float_accumulator(config.accumulation_dtype) or config.vector_unit_dtype
    )
    return Record(
        name=op.name,
        result=_dtype(dtype),
        result_bytes=dtype.itemsize if dtype.is_floating_point else 0,
        accumulator=_dtype(accumulator),
        accumulator_bytes=accumulator.itemsize,
        operands=[_operand_facts(op, i, config) for i in (0, 1)],
        conv=is_conv2d(op),
        kernel=extract_kernel(read_kernel(op)) if is_conv2d(op) else None,
        one_row=is_fully_connected(op) if rows is None else rows == 1,
    )


def _vector_facts(op, config):
    """An op that is no product, as ``VectorOp`` (``units.rs``) reads it."""
    name = op_name(op)
    dequantized = cast = None
    computed = []
    if op.target in _DEQUANTIZES:
        source = op.args[0]
        codes = _reads_codes(op, config)
        dequantized = Record(
            source=source.name,
            stored=_dtype_name(source),
            computed=_dtype(_value(op).dtype),
            codes=codes,
            decoded_by_matrix=codes
            and _undecodable_codes(op, config)
            and _decoding_path(op) is not None,
        )
    elif getattr(op.target, "namespace", None) == "quantized_ops":
        computed = [_value(op.args[0]).dtype]
    else:
        if is_float_cast(op):
            cast = (_dtype_name(op.args[0]), _dtype_name(op))
        computed = _computed_dtypes(op)
    # Only elementary operations ask for a stage. The others are views or
    # decomposed.
    needs_stage = not (
        is_pooling(op)
        or op.target in _OWN_PLANNER_OPS
        or op.target in CAST_OPS
        or name in _VIRTUAL_OPS
    )
    reads_tensor = any(produces_tensor(n) for n in op.all_input_nodes)
    return Record(
        name=op.name,
        computed=[_dtype(d) for d in computed],
        dequantized=dequantized,
        cast=cast,
        kernel=extract_kernel(read_kernel(op)) if needs_stage else None,
        reduced=(
            _reduction_row(op)
            if name in ("sqrt", "rsqrt", "pow") and reads_tensor
            else None
        ),
    )


def unit_of(op, config, rows=None):
    """Extract the FX facts the shared fusion driver asks for before search."""
    if is_scalar_work(op):
        return OpUnit(
            HOST_UNIT,
            f"{op.name} is scalar work: no unit computes one element",
            scalar_work=True,
        )
    if op.target is _CLONE:
        return OpUnit(HOST_UNIT)
    if op.target is _SPMM_CSR:
        return OpUnit("spmm")
    if is_gemm_op(op):
        return OpUnit(
            **native_backend(config).matrix_unit(
                _matrix_facts(op, config, rows)
            )
        )
    if (
        op.op != "call_function"
        or not produces_tensor(op)
        or is_nop(op)
        or op.target in _FLASH_ATTENTIONS
        or (
            getattr(op.target, "namespace", None) not in _MODEL_OP_NAMESPACES
            and not is_kernel_node(op)
        )
    ):
        return OpUnit(VECTOR_UNIT)
    return OpUnit(
        **native_backend(config).vector_unit(_vector_facts(op, config))
    )


def reduction_width(op, config):
    return (
        config.matrix_vector_lanes if unit_of(op, config).unit == "mvm" else 1
    )


@dataclass(frozen=True)
class SearchOptions:
    tolerance: float | None
    # Elements per loop a tile may cut, or a mapping's blocks, orders and
    # shares and whether it splits a batch dim.
    pinned: list | tuple | None = None


def _argument(value, known):
    """An op's argument as plain data for ``Arg`` (``program.rs``); ``known``
    has that of every node read so far."""
    if isinstance(value, Node):
        return known[value]
    if isinstance(value, (tuple, list)):
        return [_argument(v, known) for v in value]
    if isinstance(value, torch.dtype):
        return Record(dtype=(_dtype(value), get_dtype_width(value)))
    if isinstance(value, (torch.memory_format, torch.layout, torch.device)):
        return Record(literal=(type(value).__name__, _dtype(value)))
    return value


def _picks(op):
    """The nodes that pick a result of ``op``, by the result's index."""
    return {n.args[1]: n for n in op.users if n.target is operator.getitem}


def kernel_values(graph):
    """The nodes of ``graph`` that hold one tensor each, in order: a plan
    names a value by its place among them."""
    return [n for n in graph.graph.nodes if n.op != "output" and not _picks(n)]


def _typed(dtype):
    """A dtype as ``Dtype`` (``program.rs``) reads it."""
    return _dtype(dtype), get_dtype_width(dtype)


def _named_arguments(node, known):
    """The arguments of ``node``, by the names of its schema.

    Returns:
        Those it was given, first the ones by place; the number of these; and
        those that need not be given, as the schema has them where that is
        not None.
    """
    schema = node.target._schema.arguments
    given = [(a.name, x) for a, x in zip(schema, node.args)]
    named = [*given, *node.kwargs.items()]
    return (
        [(name, _argument(x, known)) for name, x in named],
        len(given),
        [
            (a.name, _argument(a.default_value, {}))
            for a in schema
            if a.default_value is not None
        ],
    )


def extract_kernel(graph):
    """The kernel ``graph`` as plain data for ``Kernel::from_fx``
    (``program.rs``).

    Args:
        graph: The kernel as ``read_kernel`` gives it.

    Returns:
        A record of its program, whose inputs and results are told by their
        place among its values, and how the kernels its sparse matrix links it
        to were cut.
    """
    values = kernel_values(graph)
    ids = {n: i for i, n in enumerate(values)}
    known = {n: Record(node_id=i) for n, i in ids.items()}
    links = graph.node.meta.get(LINKED_RESULTS_META, {})
    producer = links.get("producer")
    consumer = links.get("consumer") or links.get("peer")

    def buffer_shape(result, name):
        return next(
            b.shape for b in kernel_buffers(result.passes) if b.name == name
        )

    tables = {
        n.kwargs.get("input_code")
        for n in graph.graph.nodes
        if n.target == torch.ops.quantized_ops.conv2d_mx.default
    }

    def constant(n):
        if not graph.whole.get(n):
            return None
        if n not in tables or n.value.is_meta:
            return []
        return n.value.flatten().tolist()

    def value(n):
        return Record(
            name=n.name,
            shape=graph.shapes[n],
            computed_as=_typed(graph.dtypes[n]),
            stored_as=_typed(graph.logical.get(n) or graph.dtypes[n]),
            reads_again=ids.get(graph.input_reads.get(n)),
            constant=constant(n),
        )

    def op(n):
        args, positional, defaults = _named_arguments(n, known)
        # A traced call has them in this order, whatever the graph's was.
        order = [argument.name for argument in n.target._schema.arguments]
        args.sort(key=lambda named: order.index(named[0]))
        picks = _picks(n) or {0: n}
        returned = range(len(n.target._schema.returns))
        return Record(
            name=n.name,
            target=str(n.target),
            args=args,
            positional=positional,
            defaults=defaults,
            results=[ids.get(picks.get(i)) for i in returned],
            outlier_rate=n.meta.get("outlier_rate", 0.0),
        )

    body = Record(
        ops=[
            op(n)
            for n in graph.graph.nodes
            if n.op == "call_function" and n.target is not operator.getitem
        ],
        inputs=[ids[n] for n in graph.inputs],
        results=[known[n] for n in graph.results],
    )
    return Record(
        name=graph.node.name,
        program=Record(values=[value(n) for n in values], bodies=[body]),
        producer=(
            (
                *producer.tiling.tile_sizes[-2:],
                buffer_shape(producer, "data")[-1],
            )
            if producer
            else None
        ),
        consumer=buffer_shape(consumer, "table")[-2:] if consumer else None,
    )


def _starts_run(index, length):
    """A step's test that ``index`` is the first of a run of ``length``."""
    return index % length == 0


_TESTS = {
    "==": operator.eq,
    ">": operator.gt,
    "<": operator.lt,
    "starts": _starts_run,
}


def _entry(loops):
    """The grid dims of ``loops`` as a spec names them."""
    if len(loops) < 2:
        return loops[0] if loops else None
    return loops


def _guards(steps):
    """The conditions of ``steps`` (``Condition``, ``plan.rs``)."""
    return tuple(
        (_entry(condition["loops"]), value, _TESTS[test])
        for condition in steps
        for test, value in [condition["test"]]
    )


def _offsets(window):
    return tuple(start["moves"] or start["at"] for start in window["start"])


def _part(spec, window):
    """``spec``, or the part of it ``window`` names."""
    if window is None:
        return spec
    steps = window["step"] if set(window["step"]) - {1} else None
    return Window(spec, _offsets(window), window["count"], steps)


def _tile_fields(tile):
    """The fields of a spec that say which blocks its tile holds."""
    hold = tuple(dim["hold"] for dim in tile)
    wrap = tuple(dim["wrap"] for dim in tile)
    return dict(
        index_map=tuple(_entry(dim["loops"]) for dim in tile),
        repeat=hold if set(hold) - {1} else None,
        wrap=wrap if any(wrap) else None,
    )


def _types(typed):
    """The dtype fields of a spec."""
    return dict(
        dtype=getattr(torch, typed["dtype"]),
        logical_dtype=typed["logical_dtype"],
    )


def _sizes(tile):
    return tuple(dim["size"] for dim in tile)


def _load_spec(buffer, load, source, on):
    """The spec of a load into ``buffer`` of the kernel input ``source`` that
    runs on the steps ``on``."""
    moves = load["moves"]
    window, pad = moves["window"], moves["pad"]
    same = dict(
        name=load["name"],
        source=source if source != load["name"] else None,
        **_types(load if load["dtype"] else buffer),
    )

    def spec(tile, **fields):
        return InputSpec(
            _sizes(tile),
            is_broadcast=tuple(dim["stretched"] for dim in tile),
            **_tile_fields(tile),
            **same,
            **fields,
        )

    how = dict(
        source_shape=moves["seen_as"],
        region=window and (_offsets(window), window["count"], window["step"]),
        permutation=moves["order"],
        strides=moves["pitch"],
        **(
            dict(pad=pad["before"], bounds=pad["bounds"], pad_value=pad["fill"])
            if pad
            else {}
        ),
    )
    if moves["landed"] is not None:
        how = dict(landed=spec(moves["landed"], **how))
    return spec(load["tile"] or buffer["tile"], guards=_guards(on), **how)


def _store_spec(buffer, store, shape, stored_from=None):
    """The spec of a store of ``buffer`` into a result of this shape."""
    moves = store["moves"]
    place = moves["place"] or dict(start=None, whole=None)
    tile = store["tile"] or buffer["tile"]
    return OutputSpec(
        moves["seen_as"] or shape,
        _sizes(tile),
        **_tile_fields(tile),
        **_types(store if store["dtype"] else buffer),
        name=store["name"],
        result=store["tensor"],
        permutation=moves["order"],
        strides=moves["pitch"],
        offsets=place["start"],
        whole=place["whole"],
        stored_from=stored_from,
        guards=_guards(store["on"]),
    )


def _buffer_spec(buffer, sources, shapes):
    """The spec of a buffer: that of the copy of all of it, if there is one.

    Args:
        buffer: The buffer as ``BufferData`` (``answer.rs``) tells it.
        sources: The names of the kernel's inputs.
        shapes: The shapes of its results.
    """
    load, store = buffer["load"], buffer["store"]
    if load:
        return _load_spec(buffer, load, sources[load["tensor"]], load["on"])
    if store:
        return _store_spec(buffer, store, shapes[store["tensor"]])
    tile = buffer["tile"]
    blocks = {}
    if any(dim["loops"] for dim in tile):
        blocks = _tile_fields(tile)
        del blocks["wrap"]
    return ScratchSpec(
        _sizes(tile),
        name=buffer["name"],
        **_types(buffer),
        **blocks,
    )


def _part_copies(planned, buffers, specs, sources, shapes):
    """The copies of parts of buffers that go with a pass, as
    ``PassGraph.finish`` takes them.

    Args:
        planned: The pass as ``PassData`` (``answer.rs``) tells it.
        buffers: The plan's buffers.
        specs: Their specs.
        sources: The names of the kernel's inputs.
        shapes: The shapes of its results.
    """
    # The steps that all loads run on are told once.
    alike = itertools.takewhile(
        lambda steps: all(step == steps[0] for step in steps),
        zip(*(load["on"] for _, _, load in planned["loads"])),
    )
    shared = [steps[0] for steps in alike]
    load_guards = _guards(shared)
    told = planned["loads"] and load_guards != _guards(planned["on"])
    loads = [
        (
            _load_spec(
                buffers[buffer],
                load,
                sources[load["tensor"]],
                load["on"][len(shared) :],
            ),
            _part(specs[buffer], part),
        )
        for buffer, part, load in planned["loads"]
    ]
    stores = [
        _store_spec(
            buffers[buffer],
            store,
            shapes[store["tensor"]],
            _part(specs[buffer], part),
        )
        for buffer, part, store in planned["stores"]
    ]
    return dict(
        loads=loads,
        load_guards=load_guards if told else None,
        stores=stores,
    )


def _build_pass(planned, buffers, copies, ops):
    """One pass of a plan, as the loop builder runs it.

    Args:
        planned: The pass as ``PassData`` (``answer.rs``) tells it.
        buffers: The specs of the plan's buffers.
        copies: The copies of parts of buffers that go with it.
        ops: The kernel's ops by name.
    """
    builder = PassGraph()
    values = [
        builder.read(
            None,
            _part(buffers[buffer], window) if whole is None else whole,
            name,
        )
        for name, whole, buffer, window in planned["reads"]
    ]
    for call in planned["ops"]:
        args = tuple(torch_argument(a, values) for a in call["args"])
        kwargs = {k: torch_argument(a, values) for k, a in call["kwargs"]}
        namespace, name, overload = call["target"].split(".")
        target = getattr(getattr(getattr(torch.ops, namespace), name), overload)
        op = ops.get(call["op"])
        if op is None:
            result = builder.call(target, *args, **kwargs)
        else:
            result = builder.copy(op, args=args, kwargs=kwargs, target=target)
        result.name = call["name"]
        picks = _picks(op) if call["parts"] else {}
        for i, part in enumerate(call["parts"]):
            if i in picks:
                pick = builder.copy(picks[i], args=(result, i), kwargs={})
            else:
                pick = builder.call(operator.getitem, result, i)
            pick.name = part
            values.append(pick)
        if not call["parts"]:
            values.append(result)
    return builder.finish(
        [torch_argument(value, values) for value, _, _ in planned["writes"]],
        [_part(buffers[b], window) for _, b, window in planned["writes"]],
        planned["units"],
        _guards(planned["on"]),
        scratch=[(table, buffers[b]) for table, b in planned["scratch"]],
        **copies,
    )


def _bank_groups(buffers):
    """The bank groups of ``(name, group)`` pairs, in order; ``None`` in a
    build without banks."""
    groups = {}
    for name, group in buffers:
        groups.setdefault(group, []).append(name)
    if None in groups:
        return None
    return tuple(tuple(groups[group]) for group in sorted(groups)) or None


def apply_plan(graph, plan, kept=None):
    """The ``TileResult`` of a plan the native planner handed over.

    Args:
        graph: The kernel as ``read_kernel`` gives it.
        plan: The plan as ``Handover`` (``answer.rs``) tells it.
        kept: The plan as Rust keeps it (``Planned``, ``program.rs``); None
            for a kernel that gets no nest of its own.
    """
    sources = [graph.names[n] for n in graph.inputs]
    shapes = [graph.shapes[n] for n in graph.results]
    specs = [
        _buffer_spec(buffer, sources, shapes) for buffer in plan["buffers"]
    ]
    ops = {
        n.name: n
        for n in graph.graph.nodes
        if n.op == "call_function" and n.target is not operator.getitem
    }
    passes = tuple(
        _build_pass(
            planned,
            specs,
            _part_copies(planned, plan["buffers"], specs, sources, shapes),
            ops,
        )
        for planned in plan["passes"]
    )
    placement = Placement(
        _bank_groups((b["name"], b["group"]) for b in plan["buffers"]),
        {buffer["name"]: buffer["slots"] for buffer in plan["buffers"]},
    )
    cost = Cost(
        float(plan["cycles"]),
        plan["dram_bytes"],
        tuple(
            (i, p["price"])
            for i, p in enumerate(plan["passes"])
            if p["price"] is not None
        ),
    )
    if plan["mapping"] is None:
        tiling = GridTiling(tuple(plan["tile"]), tuple(plan["grid"]))
    else:
        *levels, split_batch = plan["mapping"]
        tiling = MappingPoint(
            *([tuple(loop) for loop in level] for level in levels), split_batch
        )
    return TileResult(
        tiling, placement, cost, passes, tuple(plan["steps"]), kept
    )


class Candidate:
    """The FX bindings owned by one invocation of the fusion driver."""

    space = None
    key = make_passes = constraint = None
    not_built = refused = None

    def __init__(self, backend, node):
        self.backend = backend
        self.node = node

    def solve(self, tiler, pin=None):
        graph = read_kernel(self.node)
        if isinstance(pin, MappingPoint):
            pinned = (
                pin.loop_blockings,
                pin.loop_orders,
                pin.loop_partitionings,
                pin.split_batch,
            )
        else:
            pinned = list(pin.tile_sizes) if pin else None
        found = self.backend.plan(
            extract_kernel(graph),
            SearchOptions(tiler.runtime_tolerance, pinned),
        )
        refused = found["refused"]
        self.refused = (
            Counter({reason: count for _, reason, count in refused}) or None
        )
        # A kernel no tiling of which can be planned (``invalid_input``) is
        # raised as not implemented too, not as one that does not fit.
        self.not_built = {
            reason for kind, reason, _ in refused if kind != "hardware_limit"
        } or None
        self.no_pass_list = None
        if found["never_planned"]:
            ((kind, reason, _),) = refused
            self.no_pass_list = CannotFuse(
                reason, not_built=kind == "not_built"
            )
        if found["winner"] is not None:
            return apply_plan(graph, found["winner"], found["plan"])


@dataclass
class Attention:
    backend: object
    node: object
    acc_dtype: object
    bool_mask: bool
    read_extents: dict

    def solve_attention(self, tiler, sq_eff, kv_batch, head_rows):
        """The best plan of the attention.

        Args:
            tiler: The options of the search.
            sq_eff: The rows of the query with its groups folded into them.
            kv_batch: The batch dims of the key.
            head_rows: Whether a tile of rows and a head must hold whole ones
                of each other.
        """
        # Deferred: it imports this backend.
        from voyager_compiler.codegen.tiling import attention_search as shared

        node = self.node
        q, k, _ = shared.attention_shapes(node)

        def told(dtype):
            return _dtype(dtype), get_dtype_width(dtype)

        def tensor(name, n):
            bounds = self.read_extents.get(name)
            return Record(
                shape=tuple(n.value.shape),
                stored_as=told(n.meta.get("dtype") or n.value.dtype),
                unpadded=None if bounds is None else math.prod(bounds),
            )

        table = node.kwargs.get("weight_code")
        codes = None if table is None else table.value
        causal = shared.get_arg_value(node, 5, "is_causal", False)
        mask_dtype = "int1" if self.bool_mask else self.acc_dtype
        kernel = Record(
            batch=tuple(kv_batch),
            rows=sq_eff,
            query_rows=q[-2],
            key_rows=k[-2],
            head=q[-1],
            transposed=shared.query_kmajor(node),
            whole_heads=bool(head_rows),
            block=node.kwargs.get("block_size") or None,
            key_zero=(
                0
                if codes is None or codes.is_meta
                else int(codes.abs().argmin())
            ),
            causal_mask=told(mask_dtype) if causal else None,
            scores=told(self.acc_dtype),
            output=told(node.meta.get("dtype") or node.value.dtype),
            operands={
                name: tensor(name, n)
                for name, n in shared.attention_operands(node).items()
            },
            tolerance=tiler.runtime_tolerance,
        )
        # The search takes these for matmuls of any size.
        with torch.device("meta"):
            products = shared._attention_products(node, q[-2], k[-2], q[-1])
        try:
            plan = self.backend.attention(
                kernel,
                [extract_kernel(read_kernel(n)) for n in products.values()],
            )
        except ValueError as e:
            raise RuntimeError(f"{node}: {e}") from e
        products = shared._attention_products(node, *plan["tile"], plan["head"])
        tiling = shared.AttentionTiling(
            tile_sizes=tuple(plan["tile"]),
            grid=tuple(plan["grid"]),
            head_pad=plan["head"],
            products={
                name: apply_plan(read_kernel(product), planned)
                for (name, product), planned in zip(
                    products.items(), plan["products"], strict=True
                )
            },
        )
        placement = Placement(
            _bank_groups((name, group) for name, _, group in plan["buffers"]),
            {name: slots for name, slots, _ in plan["buffers"]},
        )
        cost = Cost(
            plan["cycles"], plan["dram_bytes"], passes=tuple(plan["prices"])
        )
        return TileResult(tiling, placement, cost, plan=plan["plan"])


@functools.lru_cache(maxsize=None)
def _first_position(node):
    """The first of the consecutive positions a folded constant holds, None
    for any other: the op it is computed with tells, never its contents."""
    producer = node.meta.get("producer")
    if producer is None:
        return None
    call = producer.graph.output_node().args[0]
    if not isinstance(call, Node) or call.all_input_nodes:
        return None
    first = None
    if call.target is _FULL and node.value.numel() == 1:
        first = call.args[1]
    elif call.target is _ARANGE and get_arg_value(call, 2, "step", 1) == 1:
        first = call.args[0]
    return first if isinstance(first, int) else None


class ProgramReader:
    """Reads a graph with its kernels planned as plain data for
    ``Program::from_fx`` (``program.rs``).

    A branch names the values it reads from around it anew; here it reads the
    outer values themselves.

    Attributes:
        values: A record per value, in program order.
        bodies: A record per graph that runs on its own: the program's first,
            then the branches of each condition.
        layers: The kernels, and the other ops of the program's own graph.
        known: Of each node read, how an argument names it; of one with several
            results, how it names each.
    """

    def __init__(self, model, config):
        self._config = config
        self._codebooks = collect_codebook_nodes(model)
        self._caches = model.meta.get("kv_cache_buffers", ())
        self._layer_names = {node: name for _, node, name in graph_sites(model)}
        self._taken_names = {node.name for node in model.graph.nodes}
        self._groups = {}
        self.values = []
        self.bodies = []
        self.layers = []
        self.known = {}

    def read_body(self, gm, path="", results_read=True):
        """Reads the graph ``gm``, whose parameters are new values where they
        are not ``known``.

        Args:
            gm: The graph.
            path: Where the model has ``gm``, with a dot behind it, when it is
                a branch of a condition and not the program's own graph.
            results_read: Whether anything reads what ``gm`` gives.

        Returns:
            Its place among ``bodies``.
        """
        place = len(self.bodies)
        self.bodies.append(None)
        ops, inputs, results = [], [], []
        for node in gm.graph.nodes:
            if node.op == "placeholder":
                if node not in self.known:
                    self._add_value(node)
                    inputs.append(self.known[node].node_id)
            elif node.op == "get_attr":
                if isinstance(getattr(node, "value", None), torch.Tensor):
                    name = node.name
                    if path:
                        # A branch names its weights by itself.
                        name = free_name(name, self._taken_names)
                    weight = self._weight(gm, node, path)
                    self._add_value(node, name, weight)
            elif node.op == "output":
                if results_read:
                    results = list(_argument(node.args[0], self.known))
            elif node.target is operator.getitem:
                continue
            elif (
                is_nop(node)
                and not is_aliasing_op(node)
                and node.target is not _CLONE
            ):
                # Another name for the same elements in the same shape.
                self.known[node] = self.known[node.all_input_nodes[0]]
            else:
                ops.append(self._read_op(gm, node, path))
        self.bodies[place] = Record(ops=ops, inputs=inputs, results=results)
        return place

    def _add_value(self, node, name=None, weight=None):
        """Adds what ``node`` holds, as ``name`` or by its own."""
        self.known[node] = self._add(
            name or node.name, node.value, node.meta.get("dtype"), weight
        )
        return self.known[node]

    def _add(self, name, value, stored, weight=None):
        """Adds a value; returns how an argument names it."""
        is_number = not isinstance(value, torch.Tensor)
        if is_number:
            kinds = {bool: torch.bool, int: torch.int64, float: torch.float64}
            shape, computed = [], kinds[type(value)]
        else:
            shape, computed = list(value.shape), value.dtype
        named = Record(node_id=len(self.values))
        self.values.append(
            Record(
                name=name,
                shape=shape,
                computed_as=_typed(computed),
                stored_as=_typed(stored or computed),
                weight=weight,
                is_number=is_number,
            )
        )
        return named

    def _weight(self, gm, node, path):
        element = None
        if node.value.numel() == 1 and node not in self._codebooks:
            element = constant_value(gm, node).item()
        cache = node.target in self._caches
        return path + str(node.target), cache, element, _first_position(node)

    def _add_results(self, node):
        """Adds the values ``node`` gives; returns their places."""
        value = getattr(node, "value", None)
        if value is None:
            return []
        if not isinstance(value, (tuple, list)):
            return [self._add_value(node).node_id]
        picks = _picks(node)
        stored = node.meta.get("dtype") or [None] * len(value)
        results = [
            (
                self._add_value(picks[i])
                if i in picks
                else self._add(f"{node.name}_{i}", v, stored[i])
            )
            for i, v in enumerate(value)
        ]
        self.known[node] = results
        return [result.node_id for result in results]

    def _add_layer(self, name, main_op, group, key):
        """Adds a layer; returns its place."""
        self.layers.append(
            Record(
                name=name,
                main_op=None if main_op is None else str(main_op),
                group=group,
                key=key or "",
            )
        )
        return len(self.layers) - 1

    def _read_op(self, gm, node, path):
        if "tile_result" in node.meta:
            return self._read_kernel(node)
        if node.op != "call_function" or (
            is_kernel_node(node)
            and unit_of(node, self._config).cpu_reason is None
        ):
            raise NotImplementedError(f"{node.name}: a kernel without a plan")
        if node.target is torch.ops.higher_order.cond:
            op = self._read_branch(gm, node, path)
        else:
            op = self._read_call(node)
        # An op of a branch is told apart by its condition alone.
        if path:
            return op
        # A cache's fold brings the name of its layer.
        if (scope := node.meta.get("scope")) is not None:
            op.layer = self._add_layer(*scope, None, None)
        elif (key := _digest_of(node)) is not None:
            op.layer = self._add_layer(node.name, node.target, None, key)
        return op

    def _read_kernel(self, node):
        """A kernel, whose nest takes its place."""
        anchor = get_anchor_node(node)
        plan = node.meta["tile_result"].plan
        if anchor.target in _FLASH_ATTENTIONS:
            plan = plan, extract_kernel(read_kernel(node))
        key = kernel_key(node)
        alike = None if key is None else nest_key(key, node, self._config)
        # One that cannot be compared is like no other.
        alike = node if alike is None else alike
        operands = dict.fromkeys(kernel_inputs(node))
        return Record(
            name=node.name,
            target="kernel",
            args=[("", self.known[operand]) for operand in operands],
            positional=len(operands),
            plan=plan,
            layer=self._add_layer(
                self._layer_names[node],
                anchor.target,
                self._groups.setdefault(alike, len(self._groups)),
                _digest(key),
            ),
            results=self._add_results(node),
        )

    def _read_call(self, node):
        """An op of PyTorch, or arithmetic on numbers, that the CPU runs."""
        target = node.target
        op = Record(name=node.name, positional=len(node.args))
        if isinstance(target, torch._ops.OpOverload):
            op.target = str(target)
            op.args, _, op.defaults = _named_arguments(node, self.known)
            op.float_cast = is_float_cast(node)
            if target.namespace in _MODEL_OP_NAMESPACES:
                op.computes = is_compute_op(node)
        else:
            op.target = target.__name__
            names = "btf" if target is torch.sym_ite else ("input", "other")
            args = _argument(node.args, self.known)
            op.args = list(zip(names, args, strict=True))
        op.results = self._add_results(node)
        return op

    def _read_branch(self, gm, node, path):
        predicate, *branches, operands = node.args
        gives = any(pick.users for pick in _picks(node).values())
        bodies = []
        for branch in branches:
            body = gm.get_submodule(branch.target)
            parameters = [n for n in body.graph.nodes if n.op == "placeholder"]
            for parameter, value in zip(parameters, operands):
                self.known[parameter] = _argument(value, self.known)
            inside = f"{path}{branch.target}."
            bodies.append(self.read_body(body, inside, results_read=gives))
        return Record(
            name=node.name,
            target="cond",
            args=[("predicate", _argument(predicate, self.known))],
            positional=1,
            bodies=bodies,
            results=self._add_results(node) if gives else [],
        )


def _digest(key):
    """A short name of a ``kernel_key``, the same in every compile: a time
    measured on the hardware is looked up by it.  None for a key that has no
    such name, as one that shows an address."""
    if key is None:
        return None
    text = repr(key)
    if " at 0x" in text or " object at " in text:
        return None
    return hashlib.sha1(text.encode()).hexdigest()[:12]


def _digest_of(node):
    """``_digest`` of ``node``, which is no kernel, None where it has no
    key."""
    try:
        return _digest(kernel_key(node))
    except (AttributeError, TypeError, ValueError):
        return None


def _shared_places(model, inputs, planned, stored):
    """Where the tensors lie that ``model`` shares with earlier programs, as
    ``Shared`` (``memory.rs``) reads it.

    Args:
        model: The graph.
        inputs: What it is called with.
        planned: The programs compiled before it, with their inputs; what they
            share with it keeps its address.
        stored: Tells which weights the programs share.
    """
    if planned and stored is None:
        raise ValueError("joint memory planning needs the shared tensor record")

    def shared(graph, args):
        values = iter(args)
        for node in graph.graph.nodes:
            if node.op == "placeholder":
                yield node.name, ("input", id(next(values, None)))
            elif (
                node.op == "get_attr"
                and stored is not None
                and stored.is_member(graph, node)
            ):
                yield node.name, ("weight", node.name)

    places, top = {}, 0
    for graph, args in planned:
        memory = graph.meta["memory_plan"]
        top = max(top, memory.dram_bytes)
        for name, key in shared(graph, args):
            if name in memory.allocations:
                places.setdefault(key, memory.allocations[name])
    held = {
        name: places[key]
        for name, key in shared(model, inputs)
        if key in places
    }
    return Record(held=held, top=top)


def emit(
    model,
    config,
    flat_args,
    output_dir,
    *,
    install_constants,
    planned,
    stored,
    dump_tensors,
    check_sync,
    report=None,
    check=None,
):
    """Builds the loop nest of every kernel, plans memory, synchronizes and
    writes the ``voyager`` IR, in one native call.

    From then on a call of ``model`` runs the compiled program, in which
    ``check`` grades each kernel (``NumericsCheck.nests``).
    """
    directory = Path(output_dir)
    install_constants(model)
    if report is not None and config.dram_sim:
        report = Record(
            **vars(report),
            dram_library=Path(__file__).resolve().parents[2]
            / "dram/build/libvoyager_dramsim3.so",
        )
    reader = ProgramReader(model, config)
    reader.read_body(model)
    result, program = _native.compile_program(
        reader,
        _shared_places(model, flat_args, planned, stored),
        config,
        directory,
        check_sync or dump_tensors,
        report,
    )
    # The next program in a training or KV-cache pipeline reuses these addresses.
    model.meta["memory_plan"] = Record(
        dram_bytes=result.dram_bytes, allocations=result.allocations
    )
    logger.info(
        "Memory plan: DRAM=%d bytes, Scratchpad=%d/%s bytes; %d dispatch "
        "sites, %d counters",
        result.dram_bytes,
        result.scratchpad_bytes,
        config.scratchpad_size,
        result.dispatches,
        result.counters,
    )
    if report is not None:
        model.meta["schedule"] = result.schedule
        for mismatch in result.schedule.mismatches:
            logger.warning(mismatch)
    compiled = Compiled(program, model)
    if check is not None:
        check.nests(compiled)
    model.forward = compiled.as_module().forward
    if dump_tensors:
        compiled.dump_tensors(flat_args, directory / "tensor_files")
    return Model.FromString(bytes(result.model))
