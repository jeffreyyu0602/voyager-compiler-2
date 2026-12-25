"""Voyager FX boundary. Extract one candidate, apply its winner, and export the bufferized graph."""

import functools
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
from torch.fx.operator_schemas import normalize_function

from voyager_compiler import _native
from voyager_compiler.codegen.bufferize.ops import oracle_disabled
from voyager_compiler.codegen.bufferize.utils import (
    CSR_FILL_META,
    DISPATCH_META,
    _is_operator_or_sym_call,
    collect_codebook_nodes,
)
from voyager_compiler.codegen.node_info import (
    CAST_OPS,
    PERMUTE_OP_NAMES,
    QMAP_PARAMS,
    QUANTIZE_FAMILY_OPS,
    get_dtype_width,
    is_compute_node,
    is_compute_op,
    is_data_move,
    is_float_cast,
    is_fully_connected,
    is_kernel_node,
    is_nop,
    is_pooling,
    is_relayout_op,
    is_scalar_work,
    is_view,
    op_name,
    operand_kwargs,
    owns_storage,
    passed_whole,
    produces_tensor,
    quant_param_arg_nodes,
    reduced_dims,
    store_destination,
)
from voyager_compiler.codegen.tiling import (
    HOST_UNIT,
    LINKED_RESULTS_META,
    Cost,
    FusionGroup,
    InputSpec,
    MemoryLevel,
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
from voyager_compiler.codegen.visualize import print_bufferized_graph
from voyager_compiler.codegen.voyager_ir_pb2 import Model
from voyager_compiler.hardware_config import (
    float_accumulator,
    integer_accumulation,
)
from voyager_compiler.ops import is_conv2d, is_gemm_op
from voyager_compiler.quantization import parse_dtype
from voyager_compiler.shape_prop import (
    ShapeProp,
    constant_value,
    get_arg_value,
    materialized_values,
)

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

_INSERT = torch.ops.voyager.insert.default

_ALLOC = torch.ops.voyager.alloc.default

_SUBVIEW = torch.ops.voyager.subview.default

_CLONE = torch.ops.aten.clone.default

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


def _is_nest_buffer(node: Node) -> bool:
    viewed = node
    while viewed.target is _SUBVIEW:
        viewed = viewed.args[0]
    if viewed.target is _ALLOC:
        level = get_arg_value(viewed, 2, "space", int(MemoryLevel.DRAM))
        return level != int(MemoryLevel.DRAM)
    return viewed is not node


def _space(node):
    return node.meta.get("space") if isinstance(node, Node) else None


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
        scratch=_is_nest_buffer(n),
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
    operands = [_operand_facts(op, i, config) for i in (0, 1)]
    # A conv of a built kernel was asked about before it was built.
    asked = is_conv2d(op) and not any(operand.scratch for operand in operands)
    return Record(
        name=op.name,
        result=_dtype(dtype),
        result_bytes=dtype.itemsize if dtype.is_floating_point else 0,
        accumulator=_dtype(accumulator),
        accumulator_bytes=accumulator.itemsize,
        operands=operands,
        conv=is_conv2d(op),
        kernel=extract_kernel(read_kernel(op)) if asked else None,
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
    # Only elementary operations ask for a stage. The other nodes are views,
    # decomposed, or already part of an FX buffer update.
    needs_stage = not (
        is_pooling(op)
        or op.target in _OWN_PLANNER_OPS
        or op.target in CAST_OPS
        or name in _VIRTUAL_OPS
        or any(user.target is _INSERT for user in op.users)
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
    if op.target is _CLONE and _space(op.args[0]) != "Scratchpad":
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


def _argument(value, ids):
    """An op's argument as plain data for ``Arg`` (``program.rs``)."""
    if isinstance(value, Node):
        return Record(node_id=ids[value])
    if isinstance(value, (tuple, list)):
        return [_argument(v, ids) for v in value]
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


def extract_kernel(graph):
    """The kernel ``graph`` as plain data for ``Program::from_fx``
    (``program.rs``).

    Args:
        graph: The kernel as ``read_kernel`` gives it.

    Returns:
        A record of its values, its ops with every argument, its inputs and
        results by their place among the values, and how the kernels its
        sparse matrix links it to were cut.
    """
    values = kernel_values(graph)
    ids = {n: i for i, n in enumerate(values)}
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
        computed = graph.dtypes[n]
        stored = graph.logical.get(n) or computed
        return Record(
            name=n.name,
            shape=graph.shapes[n],
            computed_as=(_dtype(computed), get_dtype_width(computed)),
            stored_as=(_dtype(stored), get_dtype_width(stored)),
            reads_again=ids.get(graph.input_reads.get(n)),
            constant=constant(n),
        )

    def op(n):
        schema = n.target._schema
        named = [(a.name, v) for a, v in zip(schema.arguments, n.args)]
        picks = _picks(n) or {0: n}
        return Record(
            name=n.name,
            target=str(n.target),
            args=[
                (name, _argument(v, ids))
                for name, v in [*named, *n.kwargs.items()]
            ],
            positional=len(named),
            results=[ids.get(picks.get(i)) for i in range(len(schema.returns))],
            outlier_rate=n.meta.get("outlier_rate", 0.0),
        )

    return Record(
        name=graph.node.name,
        values=[value(n) for n in values],
        ops=[
            op(n)
            for n in graph.graph.nodes
            if n.op == "call_function" and n.target is not operator.getitem
        ],
        inputs=[ids[n] for n in graph.inputs],
        results=[ids[n] for n in graph.results],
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


def _torch_argument(value, values):
    """An argument of a planned op as PyTorch takes it, ``values`` the nodes
    of its pass by number."""
    if isinstance(value, list):
        return [_torch_argument(v, values) for v in value]
    if not isinstance(value, tuple):
        return value
    kind, what = value
    if kind == "value":
        return values[what]
    if kind == "device":
        return torch.device(what)
    return getattr(torch, what)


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
        args = tuple(_torch_argument(a, values) for a in call["args"])
        kwargs = {k: _torch_argument(a, values) for k, a in call["kwargs"]}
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
        [_torch_argument(value, values) for value, _, _ in planned["writes"]],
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


def apply_plan(graph, plan):
    """The ``TileResult`` of a plan the native planner handed over.

    Args:
        graph: The kernel as ``read_kernel`` gives it.
        plan: The plan as ``Handover`` (``answer.rs``) tells it.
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
    return TileResult(tiling, placement, cost, passes, tuple(plan["steps"]))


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
            return apply_plan(graph, found["winner"])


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
        return TileResult(tiling, placement, cost)


def extract_program(model, inputs, planned, stored):
    if planned and stored is None:
        raise ValueError("joint memory planning needs the shared tensor record")
    existing = {}
    top = 0

    def keys(graph, args):
        values = iter(args)
        for node in graph.graph.nodes:
            if node.op == "placeholder":
                yield node, ("input", id(next(values, None)))
            elif (
                node.op == "get_attr"
                and stored is not None
                and stored.is_member(graph, node)
            ):
                yield node, ("weight", node.name)

    for graph, args in planned:
        top = max(top, graph.meta["memory_plan"].dram_bytes)
        for node, key in keys(graph, args):
            if "memory" in node.meta:
                seg = node.meta["memory"]
                existing.setdefault(key, (seg.start, seg.end))
    held = {n: existing[k] for n, k in keys(model, inputs) if k in existing}
    codebooks = collect_codebook_nodes(model)
    nodes = []
    regions = []
    namespaces = []
    used = {
        n.name
        for m in model.modules()
        if isinstance(m, torch.fx.GraphModule)
        for n in m.graph.nodes
    }

    def region(gm):
        rid = len(regions)
        ns = gm.graph._graph_namespace
        namespaces.append(
            Record(used=set(ns._used_names), counts=dict(ns._base_count))
        )
        order = []
        regions.append(order)
        ids = {}

        def arg(x):
            if isinstance(x, Node):
                return Record(node_id=ids[x])
            if isinstance(x, (list, tuple)):
                return list(map(arg, x))
            if isinstance(
                x,
                (torch.dtype, torch.layout, torch.device, torch.memory_format),
            ):
                return str(x).split(".")[-1]
            if isinstance(x, (torch.SymInt, torch.SymBool)):
                return int(x)
            return x

        for n in gm.graph.nodes:
            ident = len(nodes)
            order.append(ident)
            ids[n] = ident
            nodes.append(None)
            v = getattr(n, "value", None)
            tensor = isinstance(v, torch.Tensor)
            call = n.op == "call_function"
            target = n.target
            children = []
            args = n.args
            kwargs = {}
            scratch = {}
            if n.op == "call_module":
                children = [region(gm.get_submodule(target))]
                name = "fused"
            elif not call:
                name = n.op
            elif target is torch.ops.higher_order.while_loop:
                name = "loop"
                children = [region(gm.get_submodule(args[1].target))]
                args = args[2:]
            elif target is torch.ops.higher_order.cond:
                name = "cond"
                children = [
                    region(gm.get_submodule(a.target)) for a in args[1:3]
                ]
                args = (args[0], *args[3:])
            elif target is torch.ops.higher_order.with_scratch:
                name = "with_scratch"
                children = [region(gm.get_submodule(args[0].target))]
                args = args[1:]
                scratch = {k: ids[a] for k, a in n.kwargs["scratch"].items()}
            else:
                name = (
                    target._schema.name
                    if isinstance(target, torch._ops.OpOverload)
                    else target.__name__
                )
                normalized = normalize_function(
                    target, args, n.kwargs, normalize_to_only_use_kwargs=True
                )
                if normalized is None:
                    kwargs = dict(n.kwargs)
                    for i, a in enumerate(args):
                        key = ("input", "other")[i] if i < 2 else f"arg{i}"
                        kwargs[key] = a
                else:
                    kwargs = normalized.kwargs
                qmaps = quant_param_arg_nodes(n, QMAP_PARAMS)
                kwargs = {
                    k: arg(x)
                    for k, x in kwargs.items()
                    if x is not None
                    and not (isinstance(x, Node) and x in qmaps)
                }
            scope = n.meta.get("scope")
            stamp = n.meta.get(DISPATCH_META)
            m = stamp.tiling if stamp else None
            mapping = None
            if hasattr(m, "loop_orders"):
                mapping = Record(order=m.loop_orders, blocks=m.loop_blockings)
            elif m is not None:
                mapping = Record(tile=m.tile_sizes, grid=m.grid)
            dst = store_destination(n)
            value = v
            if isinstance(v, (list, tuple)):
                value = next(
                    (x for x in v if isinstance(x, torch.Tensor)), None
                )
            dtype = n.meta.get("dtype")
            if isinstance(dtype, (tuple, list)):
                dtype = dtype[0] if dtype else None
            if isinstance(value, torch.Tensor):
                dtype = dtype or value.dtype
            logical = n.meta.get("dtype")
            sizes = (
                [list(x.shape) for x in v if isinstance(x, torch.Tensor)]
                if isinstance(v, (list, tuple))
                else []
            )
            scalar = None
            if (
                n.op == "get_attr"
                and tensor
                and v.numel() == 1
                and n not in codebooks
            ):
                scalar = constant_value(gm, n).item()
            extents = []
            for e in n.meta.get("loop_extents") or ():
                extents.append(
                    (0, int(e), 1)
                    if isinstance(e, int)
                    else (*map(int, e[:2]), int(e[2]) if len(e) > 2 else 1)
                )
            group = n.meta.get("build_group")
            nodes[ident] = Record(
                name=n.name,
                target=name,
                inputs=[ids[x] for x in n.all_input_nodes],
                args=arg(args),
                kwargs=kwargs,
                children=children,
                scratch=scratch,
                scope=scope[0] if scope else None,
                scope_key=str(scope),
                group=group,
                anchor=str(scope[1]) if scope else str(target),
                kv=n.op == "get_attr"
                and target in model.meta.get("kv_cache_buffers", ()),
                arithmetic=is_compute_op(n)
                and target not in QUANTIZE_FAMILY_OPS,
                kernel=is_kernel_node(n),
                key=str(n.meta.get("build_key") or ""),
                bank=n.meta.get("bank_group"),
                position=n.meta.get("bank_group_position", 0),
                held=held.get(n),
                shape=(
                    list(value.shape)
                    if isinstance(value, torch.Tensor)
                    else None
                ),
                dtype=(
                    str(dtype).removeprefix("torch.")
                    if dtype is not None
                    else ""
                ),
                logical=str(logical) if logical is not None else str(dtype),
                outputs=sizes,
                bits=(
                    get_dtype_width(dtype)
                    if isinstance(value, torch.Tensor)
                    else 0
                ),
                space=n.meta.get("space") or "",
                scalar=scalar,
                scalar_type=(
                    1
                    if isinstance(v, bool) or dtype == torch.bool
                    else (
                        5
                        if isinstance(v, float)
                        or (tensor and v.dtype.is_floating_point)
                        else 4
                    )
                ),
                storage=v.untyped_storage()._cdata if tensor else 0,
                offset=v.storage_offset() if tensor else 0,
                stride=list(v.stride()) if tensor else [],
                result=(
                    "tensor"
                    if tensor
                    else (
                        "none"
                        if v is None
                        else (
                            "indices"
                            if isinstance(v, (list, tuple))
                            and all(isinstance(x, (int, bool)) for x in v)
                            else (
                                "tuple"
                                if isinstance(v, (list, tuple))
                                else "scalar"
                            )
                        )
                    )
                ),
                components=(
                    [1 if isinstance(x, bool) else 4 for x in v]
                    if isinstance(v, (list, tuple))
                    else []
                ),
                whole=n.op == "get_attr" and passed_whole(n, codebooks),
                nop=call and is_nop(n),
                view=call and is_view(n),
                store=ids.get(dst),
                compute=is_compute_node(n),
                cpu_scalar=call and is_scalar_work(n),
                operator=_is_operator_or_sym_call(n),
                product=call and is_gemm_op(n),
                extents=extents,
                units=list(stamp.units) if stamp else [],
                price=stamp.price if stamp else None,
                slots=stamp.slots if stamp else 1,
                mapping=mapping,
                fill=n.meta.get(CSR_FILL_META),
            )
        return rid

    region(model)
    return Record(
        nodes=nodes, regions=regions, used=used, top=top, namespaces=namespaces
    )


def _dump_tensors(model, args, directory):
    """Only tensor dumps need real values for the buffers and a sample tile."""
    directory.mkdir(exist_ok=True)
    with materialized_values():
        with oracle_disabled():
            ShapeProp(model, recurse=True).propagate(*args)
        ShapeProp(model).propagate(*args)
    codebooks = collect_codebook_nodes(model)

    def save(n):
        value = getattr(n, "value", None)
        if isinstance(value, torch.Tensor):
            value.detach().cpu().contiguous().float().numpy().tofile(
                directory / f"{n.name}.bin"
            )

    def visit(gm):
        for n in gm.graph.nodes:
            if n.op in ("placeholder", "get_attr"):
                if gm is model and not (n in codebooks and "qmap" in n.name):
                    save(n)
                continue
            if n.op not in ("call_function", "call_module"):
                continue
            if n.target in (
                torch.ops.higher_order.while_loop,
                torch.ops.higher_order.cond,
                torch.ops.higher_order.with_scratch,
            ):
                handles = (
                    n.args[1:2]
                    if n.target is torch.ops.higher_order.while_loop
                    else (
                        n.args[1:3]
                        if n.target is torch.ops.higher_order.cond
                        else n.args[:1]
                    )
                )
                for h in handles:
                    visit(gm.get_submodule(h.target))
            elif not is_nop(n) and n.target not in (
                operator.getitem,
                torch.ops.voyager.insert.default,
                torch.ops.voyager.subview.default,
            ):
                if is_compute_node(n):
                    for value in n.all_input_nodes:
                        save(value)
                    save(n)
                elif owns_storage(n) and n.meta.get("space") == "DRAM":
                    save(n)

    visit(model)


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
):
    """Lower the entire bufferized program in one native call."""
    directory = Path(output_dir)
    install_constants(model)
    graph = extract_program(model, flat_args, planned, stored)
    if report is not None and config.dram_sim:
        report = Record(
            **vars(report),
            dram_library=Path(__file__).resolve().parents[2]
            / "dram/build/libvoyager_dramsim3.so",
        )
    result = _native.compile_program(
        graph, config, directory, check_sync or dump_tensors, report
    )
    # The next program in a training or KV-cache pipeline reuses these addresses.
    model.meta["memory_plan"] = Record(
        dram_bytes=result.dram_bytes, scratchpad_bytes=result.scratchpad_bytes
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
    allocated = result.allocations
    for n in model.graph.nodes:
        if n.name in allocated:
            start, end = allocated[n.name]
            n.meta["memory"] = Record(start=start, end=end)
    (directory / "bufferized_pre_sync.log").write_text(
        print_bufferized_graph(model, to_string=True)
    )
    if dump_tensors:
        _dump_tensors(model, flat_args, directory / "tensor_files")
    return Model.FromString(bytes(result.model))
