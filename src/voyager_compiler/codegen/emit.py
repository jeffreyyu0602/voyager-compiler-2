"""
Loop-aware output generation for bufferized FX graphs.

Three consumers of the bufferized FX dialect (``while_loop`` + ``voyager.*``
nodes), grouped here because they share the same traversal concerns:

  * ``gen_code_bufferized``    FX graph -> ``voyager`` protobuf Model
  * ``gen_compute_graph``      FX graph -> graphviz SVG
  * ``print_bufferized_graph`` FX graph -> indented text

The protobuf is the ``voyager`` schema (``voyager_ir.proto``), which models
this dialect directly and so *replaces* — rather than reuses — the legacy
``param.proto`` emitter (``codegen/mapping.py``, still used by the
non-bufferized path).  Three ideas carry the whole translation:

  * **Every instruction stands alone.**  A ``TensorBox`` — a model input, a
    weight, a ``voyager.alloc`` — declares an allocation.
    Every *use* of it is a ``TensorBoxRef`` repeating that declaration in full
    (name, dtype, memory level and address, pipelining) under the *windowed
    source's* shape, plus the window it reads — a ``voyager.subview``, which
    for a software-pipeline slot is the slot a step picks — and
    ``output_shape``, the shape of the operand itself.  Aliasing ops and the
    ``subview`` collapse into the reference, the slot stays a *runtime* offset,
    and nothing has to be resolved to execute an instruction.
  * **Compute is destination-passing.**  ``voyager.insert(src, dst)`` is how the
    FX dialect emulates a write-to-destination; it is not an instruction.  It is
    dropped, and ``dst`` becomes the *producing* op's ``Output.destination`` —
    for a ``torch.cond``, on the producer inside *each* branch.  An ``insert``
    whose source is another buffer is a genuine move, and is emitted as a
    ``clone`` into that destination.
  * **Control logic is emitted**, tagged ``op: "cpu"``: index arithmetic,
    predicates and ``delinearize_index`` run on the control processor rather
    than the accelerator datapath, but they are real work the backend schedules.
    The only thing dropped as structure is the ``while_loop``'s trip test —
    ``while_loop`` is just how the builders spell a ``for``, and
    ``ForLoop.start/end/step`` already says it.  A one-element tensor the
    control processor computes into a local variable (``held_by_cpu``) is
    such a scalar too: its op has a scalar result, an op reading it takes
    a scalar operand, and a ``_local_scalar_dense`` of it is another name
    for it, not an instruction.
"""

import logging
import operator
import os
import signal
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from typing import Dict, List, Optional

import graphviz
import numpy as np
import torch
from tabulate import tabulate
from torch.fx import GraphModule, Node
from torch.fx.operator_schemas import normalize_function

from voyager_compiler.codegen.bufferize.ops import oracle_disabled, race_check
from voyager_compiler.codegen.bufferize.utils import (
    DISPATCH_META,
    INSTRUCTION_META,
    INSTRUCTION_OP_META,
    collect_codebook_nodes,
    computes_into_borrowed_storage,
)
from voyager_compiler.codegen.node_info import (
    QMAP_PARAMS,
    composed_window_offset,
    get_anchor_node,
    is_compute_node,
    held_by_cpu,
    is_nop,
    owns_storage,
    results_own_storage,
    placeholder_nodes,
    quant_param_arg_nodes,
    require_allocation,
    store_destination,
)
from voyager_compiler.codegen.tiling import Loop, MappingPoint
from voyager_compiler.codegen.voyager_ir_pb2 import (
    MEMORY_LEVEL_DRAM,
    MEMORY_LEVEL_IMMEDIATE,
    MEMORY_LEVEL_LOCAL_BUFFER,
    MEMORY_LEVEL_REGISTER,
    MEMORY_LEVEL_SCRATCHPAD,
    SCALAR_BOOL,
    SCALAR_F32,
    SCALAR_INDEX,
    Argument,
    LevelTiling,
    LoopBound,
    Model,
    Operation,
    PrimOp,
    ScalarValue,
    TensorBox,
    TensorBoxRef,
    Tiling,
)
from voyager_compiler.shape_prop import ShapeProp, materialized_values

logger = logging.getLogger(__name__)

WHILE_LOOP = torch.ops.higher_order.while_loop
COND = torch.ops.higher_order.cond
COMMIT = torch.ops.higher_order.commit
WITH_SCRATCH = torch.ops.higher_order.with_scratch
_INSERT = torch.ops.voyager.insert.default
_SCALAR_READ = torch.ops.aten._local_scalar_dense.default
_ALLOC = torch.ops.voyager.alloc.default
_SUBVIEW = torch.ops.voyager.subview.default

# Operand names for the Python builtins the loop control uses (``operator.eq`` /
# ``and_`` / ``add`` ...), which carry no ATen schema to normalize against.
_BUILTIN_ARG_NAMES = ("input", "other")


def _target_name(target, short: bool = False) -> str:
    if isinstance(target, torch._ops.OpOverload):
        name = target._schema.name
        return name.split("::")[-1] if short else name
    return getattr(target, "__name__", str(target))


# ===========================================================================
# 0. Asynchronous tensor-file dumping
# ===========================================================================
# Every model input / parameter is written beside ``model.txt`` so the
# hardware can be driven with real data.  The writes go to a thread pool;
# ``flush_tensor_files`` blocks until they are all on disk.


# Global variable to store the custom save function
_custom_save_function = None


def register_save_function(custom_function):
    """
    Decorator to register a custom function for saving tensors.
    The custom function should accept two arguments: tensor and filename.
    """
    global _custom_save_function
    if not callable(custom_function):
        raise ValueError("The custom function must be callable.")
    _custom_save_function = custom_function
    print(f"Custom save function '{custom_function.__name__}' registered.")
    return custom_function


_executor = ThreadPoolExecutor(max_workers=os.cpu_count() or 4)


def _write_numpy(np_array: np.ndarray, filename: str, shape: tuple):
    """Worker function: write the tensor and log when done."""
    try:
        np_array.tofile(filename)
        logger.info(f"✅ Saved tensor {shape} -> {filename}")
    except Exception as e:
        logger.error(f"❌ Failed to save tensor {shape} -> {filename}: {e}")


_pending_writes = []


def _save_tensor(tensor: torch.Tensor, filename: str):
    """Asynchronously save tensor to a binary file."""
    t = tensor.detach().cpu().contiguous().to(torch.float32)
    np_array = t.numpy()
    _pending_writes.append(
        _executor.submit(_write_numpy, np_array, filename, tuple(t.shape))
    )


def flush_tensor_files():
    """Block until every queued tensor file is on disk — the writes are handed
    to a thread pool, so a caller that reads ``tensor_files/`` as soon as
    ``compile`` returns would otherwise race them."""
    for future in _pending_writes:
        future.result()
    _pending_writes.clear()


def save_tensor(tensor, filename):
    """
    Save the tensor to a file using the custom save function if defined,
    otherwise use the default _save_tensor function.
    """
    if _custom_save_function is not None:
        _custom_save_function(tensor, filename)
    else:
        _save_tensor(tensor, filename)


# ===========================================================================
# 1. Protobuf code generation
# ===========================================================================


def _norm_extent(e):
    """Normalise a ``loop_extents`` entry to ``(start, end, step)``.

    An entry is either a bare ``end`` count (start 0, step 1) or an explicit
    ``(start, end[, step])`` tuple.
    """
    if isinstance(e, (tuple, list)):
        start, end = int(e[0]), int(e[1])
        step = int(e[2]) if len(e) > 2 else 1
        return start, end, step
    return 0, int(e), 1


def loop_extents(node) -> List[tuple]:
    """Per-dimension ``(start, end, step)`` for a flattened-grid while_loop.

    Builders tag each ``while_loop`` with ``node.meta['loop_extents']`` — the
    extents of the tile grid it iterates.
    """
    ext = node.meta.get("loop_extents")
    if ext:
        return [_norm_extent(e) for e in ext]
    # Legacy / untagged: a single loop with an unknown bound.
    return [(0, 0, 1)]


def _loop_trip(node) -> int:
    """How many times a flattened-grid while_loop runs, at least once — the
    count the emitted ``ForLoop`` bounds describe.  An FA3 sweep whose grid
    holds a single step tags ``(1, 1, 1)`` and a legacy loop is untagged; both
    would otherwise read as zero iterations."""
    count = 1
    for start, end, step in loop_extents(node):
        count *= max(1, -(-(end - start) // step))
    return count


def _trip_str(node) -> str:
    """Per-dimension bounds annotation for the text / graphviz views."""
    ext = node.meta.get("loop_extents")
    if not ext:
        return ""
    dims = []
    for start, end, step in (_norm_extent(e) for e in ext):
        dims.append(
            str(end) if (start, step) == (0, 1) else f"{start}:{end}:{step}"
        )
    return f" trip=[{', '.join(dims)}]"


# A mapping has four levels (PE / L1 / L2 / DRAM), but the DRAM blocking is
# already explicit as the emitted loop nest, so only L1 and L2 are
# serialized.
_TILING_NUM_LEVELS = 3


def _build_tiling(node) -> Optional[Tiling]:
    """The mapping of a dispatch running a tiled matrix op
    (``DispatchStamp.tiling``, stamped on the node by its builder), as a
    ``Tiling``; ``None`` when no mapping tiled the node -- a GEMV's, vector
    op's or pool's tiling is a grid.  ``LoopIndex`` is numbered like the
    mapping's loop ids (``Loop``), so they map across directly.  A
    level's loops are written in order rank; a loop blocked at a level that
    gives it no rank could not be placed and would be dropped, so that
    mapping is rejected.

    Raises:
        ValueError: A level blocks a loop it assigns no order to.
    """
    stamp = node.meta.get(DISPATCH_META)
    if stamp is None or not isinstance(stamp.tiling, MappingPoint):
        return None
    mapping = stamp.tiling
    tiling = Tiling(name=node.name)

    for level in range(1, _TILING_NUM_LEVELS):  # skip level 0 (the PE)
        lt = LevelTiling()
        loop_index = 0
        while loop_index < len(Loop):
            matched = False
            for loop in range(len(Loop)):
                if mapping.loop_orders[loop][level] == loop_index:
                    lt.loop_bounds.append(
                        LoopBound(
                            loop=loop,
                            bound=mapping.loop_blockings[loop][level],
                        )
                    )
                    loop_index += 1
                    matched = True
                    break
            if not matched:
                break
        for loop in range(len(Loop)):
            if (
                mapping.loop_blockings[loop][level] > 1
                and mapping.loop_orders[loop][level] >= loop_index
            ):
                raise ValueError(
                    f"{node.name}: level {level} blocks loop {loop} by "
                    f"{mapping.loop_blockings[loop][level]} but ranks it "
                    f"{mapping.loop_orders[loop][level]}, past the "
                    f"{loop_index} loops placed; the Tiling would drop it"
                )
        tiling.level_tilings.append(lt)
    return tiling


# --- small readers over the shape-propagated graph ---------------------------


def _value(node):
    """The value ShapeProp stamped on a node: a tensor, an index vector (a list
    of ints), or a scalar."""
    return getattr(node, "value", None)


def _is_tensor(node) -> bool:
    return isinstance(node, Node) and isinstance(_value(node), torch.Tensor)


def _result_slots(node, stored):
    """Which results of ``node`` does its ``Operation`` list?  A reader
    takes ``Operation.outputs`` by position, so every result up to the last
    stored one is listed, in result order.  A stored result is listed as
    written; one nothing stores is listed with no result type, which only
    an op tagged ``cpu`` may have (one computing into no storage it
    borrows, ``computes_into_borrowed_storage``, as ``_call`` tags it): the
    control processor computes the result and drops it, while the backend
    resolves every output of a datapath op.

    Args:
        node: An op of several results.
        stored: The indexes of the results that are stored.

    Returns:
        The result indexes to list, in order; none when nothing is stored.

    Raises:
        NotImplementedError: A datapath op computes a result nothing stores
            ahead of one that is stored.
    """
    if not stored:
        return range(0)
    listed = range(max(stored) + 1)
    unread = sorted(set(listed) - set(stored))
    if unread and computes_into_borrowed_storage(node):
        raise NotImplementedError(
            f"'{node.name}': results {unread} are stored nowhere, ahead of "
            "a result that is; the backend resolves every output of a "
            "datapath op"
        )
    return listed


def _is_index_vector(node) -> bool:
    """A node producing a *tile index* — the list of per-dimension coordinates
    ``delinearize_index`` returns, which the component ``getitem``s read."""
    val = _value(node)
    return isinstance(val, (tuple, list)) and all(
        isinstance(v, (int, bool)) for v in val
    )


def _dtype_str(node) -> str:
    """The logical (quantized) dtype the bufferizer derived (``int4``,
    ``fp8_e5m3``) when there is one, else the physical torch dtype."""
    dtype = node.meta.get("dtype")
    if isinstance(dtype, str):
        return dtype
    return str(_value(node).dtype).split(".")[1]


def _scalar_type(value):
    """The IR type of scalar ``value``: a Python scalar, or a one-element
    tensor the CPU holds."""
    if isinstance(value, torch.Tensor):
        if value.dtype == torch.bool:
            return SCALAR_BOOL
        if value.dtype.is_floating_point:
            return SCALAR_F32
        return SCALAR_INDEX
    if isinstance(value, bool):
        return SCALAR_BOOL
    if isinstance(value, float):
        return SCALAR_F32
    return SCALAR_INDEX


def _outputs_of(gm: GraphModule) -> List:
    outs = next(n for n in gm.graph.nodes if n.op == "output").args[0]
    return list(outs) if isinstance(outs, (tuple, list)) else [outs]


def _component_names(node) -> List[str]:
    """SSA name of each component of an index vector.  A component is named
    after the ``getitem`` that reads it (so the ``getitem`` itself needs no
    instruction — it *is* the name), or positionally if nothing reads it."""
    names = [f"{node.name}_{i}" for i in range(len(_value(node)))]
    for u in node.users:
        if u.target is operator.getitem and isinstance(u.args[1], int):
            names[u.args[1]] = u.name
    return names


# ---------------------------------------------------------------------------
# The emitter
# ---------------------------------------------------------------------------


class _Emitter:
    """Walks a bufferized FX graph twice.

    **Bind** resolves identity: which storage every tensor node names (threading
    each region's placeholders to the operands bound to them), and which op
    every ``voyager.insert`` is really the store of.

    **Emit** then serializes, reading those two maps.  Splitting them is what
    lets a destination reach *backwards* into a ``cond`` branch that was already
    walked, and a slot ``select`` inside a loop body resolve to an ``alloc``
    declared outside it.
    """

    def __init__(self, model: GraphModule, dump_dir: Optional[str]):
        self.model = model
        self.dump_dir = dump_dir
        # Per-region lexical scope: a placeholder -> the ref/scalar it is bound
        # to in the enclosing region.
        self.envs: Dict[GraphModule, Dict[Node, object]] = {}
        # Declared storage.
        self.boxes: Dict[str, Node] = {}
        # Destination-passing: producer -> {output index: destination}.
        self.dest: Dict[Node, Dict[Optional[int], TensorBoxRef]] = {}

    # --- references ------------------------------------------------------

    def _ref(self, node, env, internal=frozenset()) -> TensorBoxRef:
        """``node`` as an operand: the allocation it names, described in full.

        The reference repeats the allocation — name, dtype, memory level and
        address, pipelining — so an instruction is executable without resolving
        anything else.  ``box.shape`` stays in the window's coordinate system
        (see ``_window``); the shape of the operand itself is
        ``output_shape``, ``node``'s own whenever an aliasing op (a reshape, a
        rank-reducing ``subview``) stands between the two.
        """
        ref = self._resolve(node, env, internal)
        value = _value(node)
        if isinstance(value, torch.Tensor):
            if owns_storage(node):
                # A ref carried through ``env`` keeps the shape stamped at its
                # bind site; a fresh box is its own operand, at the declared
                # shape (one slot's payload — not ``value.shape``, which still
                # leads with the slot dim).
                if not ref.output_shape:
                    ref.output_shape.extend(ref.box.shape)
            else:
                del ref.output_shape[:]
                ref.output_shape.extend(int(d) for d in value.shape)
                ref.box.dtype = _dtype_str(node)
        return ref

    def _resolve(self, node, env, internal) -> TensorBoxRef:
        """The storage ``node`` names.  Views (slots, reshapes, casts) and
        region boundaries are transparent: they resolve to the box that owns the
        bytes, plus the window a ``voyager.subview`` reads of them.

        ``internal`` is the set of values a fused group computes.  One of those
        names the ``PrimOp`` that produced it — it has no storage at all
        (it never leaves the datapath); the reference only says *which* op of
        the fusion the operand comes from.
        """
        if node in internal:
            return TensorBoxRef(box=TensorBox(node=node.name))

        if node in env:
            ref = TensorBoxRef()
            ref.CopyFrom(env[node])
            return ref

        if owns_storage(node):
            return TensorBoxRef(box=self._tensor_box(node))

        if node.op == "call_function":
            if node.target is _SUBVIEW:
                return self._window(node, env, internal)
            if is_nop(node):
                return self._ref(node.args[0], env, internal)
            if (destination := store_destination(node)) is not None:
                # A host store's result is the destination it wrote.
                return self._resolve(destination, env, internal)
            if node.target is operator.getitem:
                ref = self.dest.get(node.args[0], {}).get(node.args[1])
                if ref is not None:
                    out = TensorBoxRef()
                    out.CopyFrom(ref)
                    return out

        if (dest := self.dest.get(node)) is not None and None in dest:
            ref = TensorBoxRef()
            ref.CopyFrom(dest[None])
            return ref

        raise ValueError(
            f"'{node.name}' ({node.target}) is used as a tensor operand but "
            f"names no storage: it is neither a buffer nor a value written to "
            f"one by voyager.insert"
        )

    def _window(self, node, env, internal) -> TensorBoxRef:
        """A ``voyager.subview`` is not an instruction: it *is* the reference
        the operand makes to the buffer it windows.  Its arguments pass straight
        through — an offset may be a runtime scalar (the slot a step writes),
        while sizes and strides are static.

        The window indexes its source's presented dims, so ``box.shape`` is
        set to them: offsets / sizes / strides read against it one entry for
        one, and row-major strides over it are the allocation's true element
        strides (the views the resolution crosses are order-preserving).  The
        referenced dims of a pipelined buffer are ``[slot_count, *shape]``, so
        dim 0 offsets the slot, the backend pitches it by
        ``bank_stride_bytes``, and ``box.shape`` stays the payload of one
        slot.  A window over the *whole* referenced buffer is the buffer, and
        is left off.  ``squeeze_dim`` is not addressing — it is the rank the
        *tensor* takes (``output_shape``), and the bytes it names are the
        same.

        A subview of a source that already carries a window (a tile's
        sub-slice picked off a ``get_slot`` slot) folds into the one window
        the reference carries — see ``_compose_window``.
        """
        source, offsets, sizes, strides = node.args[:4]
        ref = self._ref(source, env, internal)
        shape = list(_value(source).shape)
        if (
            all(o == 0 for o in offsets)
            and list(sizes) == shape
            and all(s == 1 for s in strides)
        ):
            return ref  # the whole window (or buffer)
        if ref.offsets:
            return self._compose_window(
                node, ref, shape, offsets, sizes, strides, env
            )
        dims = shape
        if ref.box.bank_count > 1 and dims[:1] == [ref.box.bank_count]:
            dims = dims[1:]  # the slot dim is banking, not a tensor dim
        elif (
            ref.box.bank_count == 1
            and dims[:1] == [1]
            and len(dims) == len(ref.box.shape) + 1
        ):
            # One slot, whose index is always 0: the reference names none,
            # as a whole-slot pick resolves to the buffer itself.
            dims = dims[1:]
            offsets, sizes, strides = offsets[1:], sizes[1:], strides[1:]
        del ref.box.shape[:]
        ref.box.shape.extend(int(d) for d in dims)
        ref.offsets.extend(self._scalar(o, env) for o in offsets)
        ref.sizes.extend(int(s) for s in sizes)
        ref.strides.extend(int(s) for s in strides)
        return ref

    def _compose_window(
        self, node, ref, shape, offsets, sizes, strides, env
    ) -> TensorBoxRef:
        """Fold a subview of an already-windowed source into the one window a
        ``TensorBoxRef`` carries.

        View lowering restates a window of a window over its buffer within
        one graph (``lower_views``); a region's operand (a loop body's, a
        branch's, a fused kernel's) is a placeholder there, and the window
        it stands for is known only here, where ``bind`` ties it to the
        caller's reference.  So emit composes across that binding alone, and
        only through dims the carried window squeezed: its dims match the
        new subview's one for one by size, a carried size-1 dim the source
        no longer presents passing through (unambiguous, as an offset into
        a size-1 dim can only be 0).  Per matched dim the strides multiply,
        the new sizes stand, and the offsets compose by the rule view
        lowering composes by (``composed_window_offset``); a dim whose sum
        no one scalar carries raises.
        """
        composed = TensorBoxRef()
        composed.CopyFrom(ref)
        del composed.offsets[:]
        del composed.sizes[:]
        del composed.strides[:]
        j = 0
        for inner_off, inner_size, inner_stride in zip(
            ref.offsets, ref.sizes, ref.strides
        ):
            if j >= len(shape) or inner_size != shape[j]:
                if inner_size != 1:
                    raise ValueError(
                        f"'{node.name}': the windowed source's shape "
                        f"{shape} does not match the carried window's "
                        f"sizes {list(ref.sizes)}"
                    )
                # A squeezed dim of the carried window: the new subview
                # never sees it, so it passes through unchanged.
                composed.offsets.append(inner_off)
                composed.sizes.append(inner_size)
                composed.strides.append(inner_stride)
                continue
            outer_off = offsets[j]
            outer_size = int(sizes[j])
            outer_stride = int(strides[j])
            j += 1
            carried = (
                inner_off.int_value
                if inner_off.WhichOneof("value") == "int_value"
                else inner_off
            )
            offset = composed_window_offset(
                carried,
                outer_off if isinstance(outer_off, Node) else int(outer_off),
                int(inner_stride),
            )
            if offset is None:
                raise ValueError(
                    f"'{node.name}' offsets a dim of '{ref.box.node}' whose "
                    f"window already offsets it at runtime: the sum does "
                    f"not fit one ScalarValue"
                )
            if isinstance(offset, int):
                off = ScalarValue(int_value=offset)
            elif isinstance(offset, Node):
                off = self._scalar(offset, env)
            else:
                off = offset
            composed.offsets.append(off)
            composed.sizes.append(outer_size)
            composed.strides.append(int(inner_stride) * outer_stride)
        if j != len(shape):
            raise ValueError(
                f"'{node.name}': the windowed source's shape {shape} does "
                f"not match the carried window's sizes {list(ref.sizes)}"
            )
        return composed

    def _scalar(self, value, env) -> ScalarValue:
        """``value`` as a scalar operand — a literal, or the SSA name of one
        computed elsewhere (a loop index, a predicate, an address term).  A
        reference states its type, so it need not be resolved against its
        defining op to know what it is; a literal's type is the arm it sets."""
        if isinstance(value, Node):
            held = self._cpu_scalar(value, env)
            if held is not None:
                return held
            out = ScalarValue()
            if value in env:
                out.CopyFrom(env[value])
            else:
                out.node = value.name
            known = _value(value)
            if known is not None and not isinstance(
                known, (torch.Tensor, tuple, list)
            ):
                out.type = _scalar_type(known)
            return out
        if isinstance(value, bool):
            return ScalarValue(bool_value=value)
        if isinstance(value, int):
            return ScalarValue(int_value=int(value))
        if isinstance(value, float):
            return ScalarValue(float_value=float(value))
        raise TypeError(f"not a scalar operand: {value!r}")

    def _cpu_scalar(self, node, env) -> Optional[ScalarValue]:
        """The scalar tensor ``node`` names, when the CPU holds it in a
        local variable (``held_by_cpu``) or ``env`` binds it to one: the
        variable's SSA name, a view (a reshape, a same-dtype cast) being
        transparent.  ``None`` for a tensor in memory."""
        bound = env.get(node)
        if isinstance(bound, ScalarValue):
            out = ScalarValue()
            out.CopyFrom(bound)
            return out
        if is_nop(node):
            return self._cpu_scalar(node.args[0], env)
        # A value an ``insert`` stores names the tile it is stored in.
        if not held_by_cpu(node) or node in self.dest:
            return None
        return ScalarValue(node=node.name, type=_scalar_type(_value(node)))

    def _bind_value(self, value, env):
        """The ref a region placeholder takes from the operand bound to it."""
        if _is_tensor(value):
            scalar = self._cpu_scalar(value, env)
            return scalar if scalar is not None else self._ref(value, env)
        return self._scalar(value, env)

    def _argument(self, value, env, internal=frozenset()) -> Argument:
        arg = Argument()
        if isinstance(value, Node):
            if _is_tensor(value):
                scalar = self._cpu_scalar(value, env)
                if scalar is not None:
                    arg.scalar.CopyFrom(scalar)
                else:
                    arg.tensor_box.CopyFrom(self._ref(value, env, internal))
            elif _is_index_vector(value):
                # The whole index vector as one operand: its components by name.
                arg.scalar_list.values.extend(
                    ScalarValue(node=n, type=_scalar_type(v))
                    for n, v in zip(_component_names(value), _value(value))
                )
            else:
                arg.scalar.CopyFrom(self._scalar(value, env))
        elif isinstance(value, (list, tuple)):
            # A one-element tensor the CPU holds (``held_by_cpu``) is a
            # scalar, like the ints and index nodes beside it; an absent
            # entry (an ``index_put``'s whole dim) is a value or a reference
            # with nothing set.
            if any(
                _is_tensor(v) and self._cpu_scalar(v, env) is None
                for v in value
            ):
                arg.tensor_box_list.values.extend(
                    TensorBoxRef() if v is None else self._ref(v, env, internal)
                    for v in value
                )
            else:
                arg.scalar_list.values.extend(
                    ScalarValue() if v is None else self._scalar(v, env)
                    for v in value
                )
        elif isinstance(value, str):
            arg.str_value = value
        elif isinstance(
            value,
            (torch.dtype, torch.layout, torch.device, torch.memory_format),
        ):
            arg.str_value = str(value).split(".")[-1]
        else:
            arg.scalar.CopyFrom(self._scalar(value, env))
        return arg

    # --- bind ------------------------------------------------------------

    def bind(self, gm: GraphModule, env: Dict[Node, object]) -> None:
        self.envs[gm] = env
        named = dict(gm.named_modules(remove_duplicate=False))

        for node in gm.graph.nodes:
            if gm is self.model and _is_tensor(node) and owns_storage(node):
                self.boxes[node.name] = node

            if node.op == "call_module":
                sub = named[str(node.target)]
                self.bind(sub, self._child_env(sub, node.args, env))
            elif node.op == "call_function":
                if node.target is WHILE_LOOP:
                    self._bind_loop(node, named, env)
                elif node.target is COND:
                    operands = list(node.args[3]) if len(node.args) > 3 else []
                    for graph_arg in (node.args[1], node.args[2]):
                        branch = named[str(graph_arg.target)]
                        self.bind(
                            branch, self._child_env(branch, operands, env)
                        )
                elif node.target in (COMMIT, WITH_SCRATCH):
                    sub = named[str(node.args[0].target)]
                    self.bind(sub, self._child_env(sub, node.args[1:], env))
                elif node.target is _INSERT:
                    self._bind_insert(node, gm, env)
                elif node.target is _SCALAR_READ:
                    # Reading a local variable of the CPU moves nothing:
                    # the read is another name for the scalar.
                    scalar = self._cpu_scalar(node.args[0], env)
                    if scalar is not None:
                        env[node] = scalar

    def _child_env(self, sub: GraphModule, operands, env) -> Dict[Node, object]:
        """Bind a region's placeholders to the operands passed into it, so a
        reference inside the region resolves to the caller's storage."""
        return {
            ph: self._bind_value(operand, env)
            for ph, operand in zip(placeholder_nodes(sub), operands)
            if isinstance(operand, Node) or isinstance(operand, (int, float))
        }

    def _bind_loop(self, node, named, env) -> None:
        """A loop body's placeholders split in two: the *carried* scalars are
        the loop's own induction variable and iteration arguments (they keep
        their body-local SSA names), while the *additional* inputs are buffers
        the body borrows from the enclosing region."""
        body = named[str(node.args[1].target)]
        carried = list(node.args[2])
        extra = list(node.args[3]) if len(node.args) > 3 else []
        phs = placeholder_nodes(body)

        child: Dict[Node, object] = {
            ph: ScalarValue(node=ph.name, type=_scalar_type(_value(ph)))
            for ph in phs[: len(carried)]
        }
        child.update(self._child_env_from(phs[len(carried) :], extra, env))
        self.bind(body, child)
        # The trip test (``cond_fn``) is loop structure, not a region: the
        # emitted ForLoop's start/end/step already says it.

    def _child_env_from(self, phs, operands, env) -> Dict[Node, object]:
        return {
            ph: self._bind_value(operand, env)
            for ph, operand in zip(phs, operands)
            if isinstance(operand, (Node, int, float))
        }

    def _bind_insert(self, node, gm, env) -> None:
        """Resolve one destination-passing store: which op(s) actually produce
        the value, and where it lands.  A value has one destination, so a
        second store of it is an error."""
        src, dst = node.args[0], node.args[1]
        destination = self._ref(dst, env)

        producers = self._producers(src, gm, env)
        if producers is None:
            # An ``insert`` writes a *computed* value to its destination; with
            # no op producing it there is nothing to carry the destination.  A
            # builder moving one buffer into another must say so — the copy is
            # real data movement, and an ``aten.clone`` gives it a producer.
            raise ValueError(
                f"'{node.name}' stores '{getattr(src, 'name', src)}' into "
                f"'{getattr(dst, 'name', dst)}', but no op produces it: a "
                f"buffer-to-buffer move must be written as "
                f"voyager.insert(src.clone(), dst)"
            )

        for producer, index in producers:
            stores = self.dest.setdefault(producer, {})
            if index in stores:
                raise ValueError(
                    f"'{node.name}' stores '{producer.name}', which another "
                    f"voyager.insert already stores: a value has one "
                    f"destination, so a second store must copy it, "
                    f"voyager.insert(src.clone(), dst)"
                )
            stores[index] = destination

    def _producers(self, node, gm, env, index=None):
        """The op(s) whose result this store writes, as ``[(node, index)]`` — or
        ``None`` when the source is a buffer (so the store is a move, not a
        compute destination).

        A ``cond`` result has one producer *per branch*: both branches write the
        same destination, so both carry it.  A ``with_scratch`` result is its
        region's op's.
        """
        if not isinstance(node, Node):
            return None
        if node.op in ("placeholder", "get_attr"):
            return None
        if node.op == "call_module":
            return [(node, index)]
        if node.op != "call_function":
            return None
        if node.target is _ALLOC or node.target is _SUBVIEW:
            return None  # a buffer handle
        if is_nop(node):
            return self._producers(node.args[0], gm, env, index)
        if node.target is operator.getitem:
            source, slot = node.args[0], node.args[1]
            if isinstance(source, Node) and source.target is COND:
                named = dict(gm.named_modules(remove_duplicate=False))
                producers = []
                for graph_arg in (source.args[1], source.args[2]):
                    branch = named[str(graph_arg.target)]
                    result = _outputs_of(branch)[slot]
                    found = self._producers(
                        result, branch, self.envs[branch], index
                    )
                    if found is None:
                        return None
                    producers += found
                return producers
            return self._producers(source, gm, env, slot)
        if node.target is WITH_SCRATCH:
            # The op inside the region produces what the region returns.
            sub = getattr(gm, str(node.args[0].target))
            result = _outputs_of(sub)[0 if index is None else index]
            return self._producers(result, sub, self.envs[sub])
        return [(node, index)]

    # --- emit ------------------------------------------------------------

    def _call(self, node, env, internal=frozenset()) -> PrimOp:
        """One op, serialized kwargs-only: every operand under its canonical
        schema keyword, so position never carries meaning.

        ``internal`` is the set of values produced *inside* the same fused
        group.  An operand that is one names the ``PrimOp`` that computed
        it, not a ``TensorBox``: it never leaves the datapath, so it has no
        storage and no address — the reference exists only so the backend can
        see which operand comes from the previous op of the fusion.

        ``op`` is where it runs: ``call_function`` for an op computing into
        storage it does not own (``computes_into_borrowed_storage``), which
        the datapath runs or the runtime picks out by target for its CPU;
        ``cpu`` for the rest.
        """
        call = PrimOp(
            name=node.name,
            op=(
                "call_function"
                if computes_into_borrowed_storage(node)
                else "cpu"
            ),
            target=_target_name(node.target),
        )
        qmaps = quant_param_arg_nodes(node, QMAP_PARAMS)
        for key, value in self._kwargs(node).items():
            if value is None:
                continue  # an unset optional: absent, not null
            if isinstance(value, Node) and value in qmaps:
                continue  # a qmap lookup table is not emitted as an operand
            if (
                call.op == "cpu"
                and isinstance(value, Node)
                and value.op == "get_attr"
                and value.meta.get("space") != "DRAM"
                and _value(value).numel() == 1
            ):
                # A one-element constant the memory plan placed nowhere:
                # the CPU takes it as a literal, as it takes its scalars.
                literal = self._scalar(_value(value).item(), env)
                call.kwargs[key].scalar.CopyFrom(literal)
                continue
            call.kwargs[key].CopyFrom(self._argument(value, env, internal))
        return call

    def _kwargs(self, node) -> Dict[str, object]:
        normalized = normalize_function(
            node.target,
            node.args,
            node.kwargs,
            normalize_to_only_use_kwargs=True,
        )
        if normalized is not None:
            return dict(normalized.kwargs)
        # A Python builtin (loop-control ``eq`` / ``and_`` / ``add`` ...) has no
        # schema to normalize against; name its operands like the ATen binaries.
        kwargs = dict(node.kwargs)
        for i, arg in enumerate(node.args):
            name = (
                _BUILTIN_ARG_NAMES[i]
                if i < len(_BUILTIN_ARG_NAMES)
                else f"arg{i}"
            )
            kwargs[name] = arg
        return kwargs

    def _set_outputs(self, op: Operation, node, env) -> None:
        """An op's results.  An op that *creates* storage declares it; every
        other tensor result is a destination the op writes (never a value it
        yields); a scalar result, a one-element tensor the CPU holds in a
        local variable included, defines an SSA name; a DMA / wait has no
        result at all."""
        if node.op == "call_function" and owns_storage(node):
            out = op.outputs.add()
            out.name = node.name
            out.tensor_box.CopyFrom(self._tensor_box(node))
            return
        if node.op == "call_function" and results_own_storage(node):
            # Each result is the buffer its pick owns.
            # The control processor computes it on DRAM.
            picks = {pick.args[1]: pick for pick in node.users}
            for index in _result_slots(node, picks):
                out = op.outputs.add()
                if index not in picks:
                    out.name = f"{node.name}_{index}"
                    continue
                out.name = picks[index].name
                out.tensor_box.CopyFrom(self._tensor_box(picks[index]))
            return

        if _is_index_vector(node):
            for i, name in enumerate(_component_names(node)):
                out = op.outputs.add()
                out.name = name
                out.scalar = _scalar_type(_value(node)[i])
            return

        value = _value(node)
        if value is None:
            return  # a copy / async_wait: side effect only

        if (destination := store_destination(node)) is not None:
            # A host ``copy_`` / ``index_put_`` writes its destination.
            out = op.outputs.add()
            out.name = node.name
            out.destination.CopyFrom(self._ref(destination, env))
            return

        scalar = held_by_cpu(node) and node not in self.dest
        if scalar or not isinstance(value, (torch.Tensor, tuple, list)):
            out = op.outputs.add()
            out.name = node.name
            out.scalar = _scalar_type(value)
            return

        destinations = self.dest.get(node)
        if not destinations:
            raise ValueError(
                f"destination-passing violation: '{node.name}' "
                f"({node.target}) produces a tensor but no voyager.insert "
                f"stores it, so it has nowhere to write"
            )
        if None in destinations:
            out = op.outputs.add()
            out.name = node.name
            out.destination.CopyFrom(destinations[None])
            return
        slots = _result_slots(node, destinations)
        for index in slots:
            out = op.outputs.add()
            out.name = f"{node.name}_{index}"
            if index in destinations:
                out.destination.CopyFrom(destinations[index])

    def _tensor_box(self, node) -> TensorBox:
        """Declare ``node``'s storage.  A pipelined buffer records its depth and
        pitch instead of a leading slot *dimension*, so ``shape`` stays the
        payload of one slot and slot ``i`` lives at
        ``address + i * bank_stride_bytes`` (the proto keeps the bank_*
        field names)."""
        box = TensorBox(node=node.name, dtype=_dtype_str(node))
        shape = list(_value(node).shape)

        if slots := node.meta.get("slot_count", 0):
            box.bank_count = slots
            box.bank_stride_bytes = node.meta["slot_stride"]
            shape = shape[1:]  # the slot dim is not a tensor dim
        box.shape.extend(shape)

        box.memory.level = self._memory_level(node)
        if node.meta.get("space") == "Register":
            box.memory.address = int(node.meta["counter"])
            return box
        segment = node.meta.get("scratchpad") or node.meta.get("memory")
        if segment is not None:
            box.memory.address = int(segment.start)
        return box

    def _memory_level(self, node):
        """Where ``node``'s bytes live: the space bufferization annotated.  A
        Local buffer has no address: the target places it.

        A counter (an ``alloc`` at the register level) is a hardware
        register, declared with its counter id as the address.  Anything left
        unannotated is in no memory at all — a codebook or a folded constant,
        programmed into the instruction that reads it rather than fetched
        from an address.
        """
        if node.meta.get("space") == "Register":
            return MEMORY_LEVEL_REGISTER
        if node.meta.get("space") == "Scratchpad":
            return MEMORY_LEVEL_SCRATCHPAD
        if node.meta.get("space") == "Local":
            return MEMORY_LEVEL_LOCAL_BUFFER
        if node.meta.get("space") == "DRAM":
            return MEMORY_LEVEL_DRAM
        return MEMORY_LEVEL_IMMEDIATE

    def _dump(self, node) -> None:
        """Write the tensors a hardware run needs to replay this op on its own:
        a compute op's operand tiles and its result, and a DRAM buffer (which a
        whole loop is replayed against) — an ``alloc``, or a tensor the host
        materializes and the loop then loads tiles out of (a ``pad``, a slice).
        The machinery in between — the DMA, the counters, the SRAM slots, the
        index vectors — the run drives itself, so it is not dumped."""
        if self.dump_dir is None:
            return
        if is_compute_node(node):
            tensors = list(node.all_input_nodes) + [node]
        elif owns_storage(node) and node.meta.get("space") == "DRAM":
            tensors = [node]  # a buffer: its own bytes
        else:
            return
        for n in tensors:
            if _is_tensor(n):
                save_tensor(
                    n.value, os.path.join(self.dump_dir, f"{n.name}.bin")
                )

    def emit_region(self, gm: GraphModule, ops) -> None:
        env = self.envs[gm]
        named = dict(gm.named_modules(remove_duplicate=False))
        for node in gm.graph.nodes:
            self._emit(node, gm, named, env, ops)

    def _emit(self, node, gm, named, env, ops) -> None:
        if node.op == "call_module":
            ops.append(self._fused(node, named, env))
            return
        if node.op != "call_function":
            return

        if node.target is WHILE_LOOP:
            ops.append(self._loop(node, named, env))
            return
        if node.target is COND:
            ops.append(self._cond(node, named, env))
            return
        if node.target is COMMIT:
            ops.append(self._async(node, named, env))
            return
        if node.target is WITH_SCRATCH:
            self._with_scratch(node, named, env, ops)
            return
        if node.target is _INSERT:
            return  # a destination-passing store is not an instruction
        if (
            is_nop(node)
            or node.target is _SUBVIEW
            or node.target is operator.getitem
        ):
            # A name for storage someone else owns — a ``subview`` window, a
            # reshape, the unpacking of a multi-output op — not an instruction.
            return

        if node in env:
            return  # a read of a CPU local variable: bound to its name

        self._dump(node)
        op = Operation(name=node.name)
        op.prim.CopyFrom(self._call(node, env))
        self._set_outputs(op, node, env)
        if (tiling := _build_tiling(node)) is not None:
            op.tiling.CopyFrom(tiling)
        ops.append(op)

    def _fused(self, node, named, env) -> Operation:
        """A fused group (a GEMM / conv plus its tail) is one instruction: the
        ops it chains, and the destination(s) the chain writes.  Its
        intermediate values have no storage — they never leave the datapath.
        A group a builder wrote as one instruction of its target
        (``meta[INSTRUCTION_META]``) carries the instruction's form as
        ``pattern`` and the instruction by role as ``instruction``."""
        sub = named[str(node.target)]
        sub_env = self.envs[sub]
        self._dump(node)

        # The ops the fusion chains.  Their results are its transients: an
        # operand naming one names that ``PrimOp``, not storage (a view
        # over one is transparent, and resolves to the same ``PrimOp``).
        chain = [
            n
            for n in sub.graph.nodes
            if not is_nop(n) and n.op == "call_function"
        ]
        internal = frozenset(chain)

        op = Operation(name=node.name)
        for inner in chain:
            op.fused.op_list.append(self._call(inner, sub_env, internal))
        self._set_outputs(op, node, env)
        if (instruction := node.meta.get(INSTRUCTION_META)) is not None:
            op.fused.pattern = instruction.form
            self._write_instruction(op, instruction, sub, chain)
        if (tiling := _build_tiling(node)) is not None:
            op.tiling.CopyFrom(tiling)
        return op

    def _write_instruction(self, op, instruction, sub, chain) -> None:
        """Write ``instruction``, the one fused op ``op`` of submodule
        ``sub`` is, into ``op.fused.instruction``: each operator role as
        its op's target, each operand role as the op's argument -- absent
        when the op leaves it unset -- and each result role as the
        destination of the op's value among ``op.outputs``.  ``chain`` is
        the nodes of ``sub`` ``op.fused.op_list`` emits, in order, each
        op's node carrying its key in the instruction
        (``INSTRUCTION_OP_META``).

        Raises:
            ValueError: A role names an op the fused op does not emit, or a
                result no output of it writes.
        """
        message = op.fused.instruction
        prims = {
            inner.meta.get(INSTRUCTION_OP_META): prim
            for inner, prim in zip(chain, op.fused.op_list)
        }
        returned = next(n for n in sub.graph.nodes if n.op == "output")
        # Named as ``_set_outputs`` names them: a tuple's results by index.
        values = returned.args[0]
        single = not isinstance(values, (tuple, list))
        output_of = {
            value.meta.get(INSTRUCTION_OP_META): (
                op.name if single else f"{op.name}_{index}"
            )
            for index, value in enumerate([values] if single else values)
        }
        destinations = {
            out.name: out.destination
            for out in op.outputs
            if out.WhichOneof("result_type") == "destination"
        }

        def prim_of(role, key):
            if key not in prims:
                raise ValueError(
                    f"{op.name}: {instruction.form}'s {role} names op {key}, "
                    "which the fused op does not emit"
                )
            return prims[key]

        for role, key in instruction.operators:
            message.operators[role] = prim_of(role, key).target
        for role, key, argument in instruction.operands:
            kwargs = prim_of(role, key).kwargs
            if argument in kwargs:
                message.operands[role].CopyFrom(kwargs[argument])
        for role, key in instruction.results:
            output = output_of.get(key)
            if output not in destinations:
                raise ValueError(
                    f"{op.name}: {instruction.form}'s {role} is op {key}, "
                    "whose value no output of the fused op writes"
                )
            message.results[role].CopyFrom(destinations[output])

    def _loop(self, node, named, env) -> Operation:
        """A ``while_loop`` over a flattened tile grid is a counted ``for``: the
        builders emulate one with a step counter and a trip test.  The step is
        the induction variable; the remaining carried values are scalar
        iteration arguments (the software pipeline's producer / consumer
        cursors).  When the enclosing region reads the step counter's exit
        value (a kernel epilogue does: the steps actually run, which a
        ``MAX_TILES`` cut lowers), the counter is also emitted as a last
        iteration argument, since ``ForLoop`` gives the induction variable no
        exit value.  Buffers are *not* carried — they are referenced by name —
        so nothing but scalars is yielded."""
        extents = loop_extents(node)
        if len(extents) != 1:
            raise ValueError(
                f"'{node.name}' has {len(extents)} grid extents; the builders "
                f"flatten the grid into a single counted loop"
            )
        start, end, step = extents[0]

        body = named[str(node.args[1].target)]
        carried = list(node.args[2])
        phs = placeholder_nodes(body)
        results = _outputs_of(body)

        op = Operation(name=node.name)
        loop = op.loop.for_loop
        loop.iv = phs[0].name
        loop.start.int_value = start
        loop.end.int_value = end
        loop.step.int_value = step

        reads_steps = any(
            user.target is operator.getitem and user.args[1] == 0
            for user in node.users
        )
        names = [phs[i].name for i in range(1, len(carried))]
        indices = list(range(1, len(carried)))
        if reads_steps:
            names.append(f"{node.name}_steps")
            indices.append(0)

        for name, i in zip(names, indices):
            iter_arg = loop.iter_args.add()
            iter_arg.name = name
            iter_arg.type = _scalar_type(_value(phs[i]))
            iter_arg.initial.CopyFrom(self._scalar(carried[i], env))

        self.emit_region(body, loop.body.ops)
        body_env = self.envs[body]
        for i in indices:
            loop.body.yields.append(self._scalar(results[i], body_env))

        # The final value of each iteration argument, named by the handle the
        # enclosing region reads it through.
        for i in indices:
            out = op.outputs.add()
            out.name = self._result_name(node, i)
            out.scalar = _scalar_type(_value(phs[i]))
        return op

    def _result_name(self, node, index: int) -> str:
        for user in node.users:
            if user.target is operator.getitem and user.args[1] == index:
                return user.name
        return f"{node.name}_{index}"

    def _cond(self, node, named, env) -> Operation:
        """A ``torch.cond`` is a two-way region.  Its *tensor* result is not a
        value it yields: both branches write the same destination (the store
        that consumed the cond was pushed into each branch), so a branch that
        only writes buffers yields nothing."""
        op = Operation(name=node.name)
        op.cond.predicate.CopyFrom(self._scalar(node.args[0], env))

        branches = (
            (named[str(node.args[1].target)], op.cond.true_region),
            (named[str(node.args[2].target)], op.cond.false_region),
        )
        yielded = self._yielded_scalars(node, branches[0][0])
        for branch, region in branches:
            self.emit_region(branch, region.ops)
            results = _outputs_of(branch)
            for i in yielded:
                region.yields.append(
                    self._scalar(results[i], self.envs[branch])
                )

        for i in yielded:
            out = op.outputs.add()
            out.name = self._result_name(node, i)
            out.scalar = _scalar_type(_value(_outputs_of(branches[0][0])[i]))
        return op

    def _async(self, node, named, env) -> Operation:
        """A ``commit`` region: one dispatch.  Emitted as an ``AsyncOp``
        wrapping the body region (whose ops keep destination-passing, exactly
        like a top-level op), its waits -- per unit, the counter and the
        threshold that unit's pass checks before it starts -- and the counter
        its last pass posts."""
        sub = named[str(node.args[0].target)]
        op = Operation(name=node.name)
        async_op = getattr(op, "async")  # ``async`` is a Python keyword
        self.emit_region(sub, async_op.body.ops)
        dependencies = node.kwargs.get("dependencies") or {}
        post = node.kwargs.get("post")
        for unit, waits in dependencies.items():
            for counter, threshold in waits:
                wait = async_op.waits.add()
                wait.unit = unit
                wait.counter.CopyFrom(self._ref(counter, env))
                wait.threshold.CopyFrom(self._scalar(threshold, env))
        if post is not None:
            async_op.post.CopyFrom(self._ref(post, env))
        return op

    def _with_scratch(self, node, named, env, ops) -> None:
        """A ``with_scratch`` region is its op's one instruction, emitted as
        the op would be unwrapped, plus each scratch region as a keyword of
        the op -- of the anchor, in a fused group -- under the region's
        name.  A view is no instruction (``is_nop``), so a view anchor
        hands its regions to the op reading it.  The region node is the
        dispatch, so the op takes its stamp's tiling (``_build_tiling``)."""
        sub = named[str(node.args[0].target)]
        first = len(ops)
        self.emit_region(sub, ops)
        (op,) = ops[first:]
        if (tiling := _build_tiling(node)) is not None:
            tiling.name = op.name
            op.tiling.CopyFrom(tiling)
        prim = op.prim
        if op.WhichOneof("op_type") == "fused":
            group = next(n for n in sub.graph.nodes if n.op == "call_module")
            anchor = get_anchor_node(group)
            while is_nop(anchor):
                (anchor,) = anchor.users
            anchor = _target_name(anchor.target)
            prim = next(p for p in op.fused.op_list if p.target == anchor)
        for key, region in node.kwargs["scratch"].items():
            prim.kwargs[key].CopyFrom(self._argument(region, env))

    def _yielded_scalars(self, node, branch) -> List[int]:
        """The branch result slots the enclosing region actually reads *as
        scalars*.  A tensor slot is a destination (already threaded into the
        branches), and the ``1`` / ``0`` a guard branch returns is dead."""
        yielded = []
        for user in node.users:
            if user.target is not operator.getitem:
                continue
            slot = user.args[1]
            if _is_tensor(user) or not user.users:
                continue
            yielded.append(slot)
        return sorted(set(yielded))

    # --- entry point -----------------------------------------------------

    def build(self) -> Model:
        self.bind(self.model, {})

        model = Model()
        quant_params = collect_codebook_nodes(self.model)
        for node in self.model.graph.nodes:
            if node.op == "placeholder" and _is_tensor(node):
                model.inputs.append(self._tensor_box(node))
            elif node.op == "get_attr" and _is_tensor(node):
                # A tensor owning storage is one the memory plan placed.
                if "memory" in node.meta:
                    model.parameters.append(self._tensor_box(node))
            else:
                continue
            is_qmap = node in quant_params and "qmap" in node.name
            if self.dump_dir is not None and not is_qmap:
                save_tensor(
                    _value(node),
                    os.path.join(self.dump_dir, f"{node.name}.bin"),
                )

        self.emit_region(self.model, model.ops)

        env = self.envs[self.model]
        for result in _outputs_of(self.model):
            if _is_tensor(result):
                owner = self.boxes.get(self._ref(result, env).box.node)
                if owner is not None:
                    model.outputs.append(self._tensor_box(owner))
        return model


def print_layer_table(
    model: GraphModule, params: Model, to_string: bool = False
):
    """Print (or return) the bufferized ``layers.txt``: one
    ``name start end group trip`` row per layer, in execution order.

    A layer is one bufferized nest.  Its nodes all carry the same
    ``meta['scope']`` — the op bufferization replaced — and a splice lands them
    as one contiguous run, so the scope changing *is* the layer boundary, and
    naming the run's first and last op delimits the whole layer: the buffers it
    allocates, the DMA and counters around them, and the tile loop holding
    the compute.  Everything a layer needs is therefore inside its own range,
    and a nest lowered to several kernels is still one layer.  Ops between two
    ranges belong to none — they are host-side setup.

    ``group`` is an equivalence class: two layers share one exactly when
    bufferization built them from the same cached nest
    (``meta['build_group']``), so a consumer can exercise one representative
    per class.  Classes are numbered from zero in the order they first appear
    — deterministic within a file, meaningless across files.  ``trip`` is how
    many tiles the layer's loop sweeps (the longest, if it has more than one),
    1 for an untiled layer.

    Args:
        model: The bufferized graph, named and memory-planned.
        params: The emitted Model, whose top-level ``ops`` are the instructions
            a row may name — an FX node that produced none (a store folded into
            its producer, a view) is not one, and cannot bound a range.
        to_string: Return the table instead of printing it.

    Returns:
        The table text.

    Raises:
        ValueError: If a layer's ops are not contiguous, which would leave its
            range covering another layer's ops.
    """
    emitted = {op.name for op in params.ops}
    spans: Dict[str, List[Node]] = {}
    current = None

    for n in model.graph.nodes:
        if n.name not in emitted:
            continue
        scope = n.meta.get("scope")
        if scope is None and not is_compute_node(n):
            continue  # setup that belongs to no layer
        # A compute op bufferization never built has no scope, and is a layer
        # of its own under its own name.
        name = scope[0] if scope else n.name
        if name != current:
            if name in spans:
                raise ValueError(
                    f"the ops of layer '{name}' are split by '{n.name}': a "
                    f"layer is spliced as one contiguous run, so its start / "
                    f"end cannot name a range"
                )
            spans[name] = []
            current = name
        spans[name].append(n)

    rows, first = [], {}
    for name, nodes in spans.items():
        group = nodes[0].meta.get("build_group")
        trips = [
            _loop_trip(n)
            for n in nodes
            if n.op == "call_function" and n.target is WHILE_LOOP
        ]
        rows.append(
            [
                name,
                nodes[0].name,
                nodes[-1].name,
                first.setdefault(name if group is None else group, len(first)),
                max(trips, default=1),
            ]
        )

    # ``plain`` aligns the columns without rules or separators, so a row is
    # still five whitespace-separated fields that ``line.split()`` reads.
    text = tabulate(rows, tablefmt="plain")
    if to_string:
        return text
    print(text)
    return text


def gen_code_bufferized(model: GraphModule, args, output_dir=None) -> Model:
    """Generate a ``voyager`` protobuf Model from a bufferized FX graph."""
    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)

    # One recursive pass stamps every node — top level and inside every
    # while_loop / cond body + fused call_module — with a ``.value``, so the
    # emitter below just reads it (no per-body ShapeProp).  oracle_disabled:
    # bodies are walked a single iteration, where a wait may precede its copy.
    # A dump writes those values out, so it records every one of them whole.
    whole = materialized_values() if output_dir is not None else nullcontext()
    with whole, oracle_disabled():
        ShapeProp(model, recurse=True).propagate(*args)

    # One iteration is all a tile needs, but it leaves the DRAM buffers holding
    # a single tile over ``alloc``'s random fill.  A non-recursive pass runs the
    # loop for real and re-stamps only the top level, so the buffers end up with
    # the true tensors and the tiles keep theirs.  That run is the whole
    # program, so it also audits every wait (the counter oracle and the race
    # check).
    if output_dir is not None:
        with materialized_values(), race_check():
            ShapeProp(model).propagate(*args)

    return _Emitter(model, output_dir).build()


# ===========================================================================
# 2. Graphviz rendering
# ===========================================================================

# A line break inside a record label.
_LABEL_BREAK = "&#92;n"


def _wrap_long_name(name: str, max_len: int = 20) -> str:
    """Break a long node name over several label lines, at the last
    non-alphabetic character before each limit, so a box stays narrow."""
    if len(name) <= max_len:
        return name
    lines = []
    start = 0
    while start + max_len < len(name):
        end = start + max_len
        break_at = end
        for i in range(end, start, -1):
            if not name[i].isalpha():
                break_at = i + 1
                break
        lines.append(name[start:break_at])
        start = break_at
    lines.append(name[start:])
    return _LABEL_BREAK.join(lines)


def _node_label(node, named) -> Optional[str]:
    """``node``'s record label: its name (wrapped), the shape(s) it produces,
    and the dtype when that is worth saying — the logical (quantized) one the
    quantizer stamped, else a physical one that is not the default float.  A
    fused submodule adds the ops it chains as a second field.

    ``None`` for a node that produces no tensor, which gets no box at all.
    """
    val = getattr(node, "value", None)
    dtype = node.meta.get("dtype")
    parts = [_wrap_long_name(node.name)]

    if isinstance(val, torch.Tensor):
        parts.append(str(tuple(val.shape)))
        if dtype is not None:
            parts.append(str(dtype))
        elif val.dtype not in (torch.float, torch.bfloat16):
            parts.append(str(val.dtype))
    elif isinstance(val, (tuple, list)) and all(
        isinstance(t, torch.Tensor) for t in val
    ):
        parts.append(", ".join(str(tuple(t.shape)) for t in val))
        dtypes = [t.dtype for t in val]
        if isinstance(dtype, (list, tuple)):
            dtypes = [d or physical for d, physical in zip(dtype, dtypes)]
        if any(d not in (torch.float, torch.bfloat16) for d in dtypes):
            parts.append(", ".join(str(d) for d in dtypes))
    else:
        return None

    label = _LABEL_BREAK.join(parts)
    sub = named.get(str(node.target)) if node.op == "call_module" else None
    if isinstance(sub, GraphModule):
        label += "|" + _LABEL_BREAK.join(
            n.name for n in sub.graph.nodes if n.op == "call_function"
        )
    # ``<`` and ``>`` are record-label port syntax, so a dtype or shape holding
    # one has to be escaped.
    return ("{" + label + "}").replace("<", r"\<").replace(">", r"\>")


def _render(model: GraphModule, output_file: str) -> None:
    """Draw one box per node and one edge per use, then write the SVG.

    A constant gets a box of its own beside each use: one shared box with an
    edge to every user, such as a causal mask feeding each layer, stretches
    edges across the whole graph and makes the layout blow up.
    """
    g = graphviz.Digraph()
    named = dict(model.named_modules(remove_duplicate=False))
    edges = []

    for node in model.graph.nodes:
        if node.op == "get_attr" and not require_allocation(node):
            continue
        label = _node_label(node, named)
        if label is None:
            continue
        if node.op == "get_attr":
            for u in node.users:
                box = f"{node.name}@{u.name}"
                g.node(box, label=label, shape="Mrecord")
                edges.append((box, u.name))
            continue
        g.node(node.name, label=label, shape="Mrecord")
        edges += [(node.name, u.name) for u in node.users]

    g.edges(edges)
    g.render(output_file, format="svg", cleanup=True)


def gen_compute_graph(
    model: GraphModule,
    output_file: str = "compute_graph",
    timeout: Optional[float] = 300,
) -> None:
    """Render an FX graph to ``<output_file>.svg``.

    Args:
        model: The graph to draw.  Shapes must already be propagated — a node
            with no value produces no box.
        output_file: Path without extension; ``.svg`` is appended.
        timeout: Seconds to allow the build + render, or ``None`` for no limit.
            Graphviz can take minutes on a large graph, and the picture is a
            debug aid, so exceeding it prints a warning and skips the render
            rather than raising.  Implemented with ``SIGALRM``, so it only
            works on the main thread of a POSIX process.
    """
    if timeout is None:
        _render(model, output_file)
        return

    class _RenderTimeout(Exception):
        pass

    def _on_timeout(signum, frame):
        raise _RenderTimeout

    old_handler = signal.signal(signal.SIGALRM, _on_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout)
    try:
        _render(model, output_file)
    except _RenderTimeout:
        print(
            f"WARNING: gen_compute_graph exceeded {timeout:g}s; "
            "skipping compute graph rendering."
        )
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


# ===========================================================================
# 3. Indented text printer
# ===========================================================================

# Short names for the builtin torch dtypes used in the ``<shape x dtype>``
# annotation (custom quantized dtypes carry their own string, e.g. ``int6``,
# used verbatim).
_DTYPE_SHORT = {
    torch.float32: "f32",
    torch.float64: "f64",
    torch.float16: "f16",
    torch.bfloat16: "bf16",
    torch.int8: "i8",
    torch.uint8: "u8",
    torch.int16: "i16",
    torch.int32: "i32",
    torch.int64: "i64",
    torch.bool: "bool",
}


def _type_str(node) -> str:
    """MLIR-like ``<DxDx...xdtype>`` (plus ``, space`` when known) for a node
    that produces a single tensor; ``""`` otherwise (multi-output / scalar /
    unknown).

    The dtype is the custom (quantized) ``meta['dtype']`` string (e.g.
    ``int6``) used verbatim when set, else a short name for the builtin torch
    dtype (``f32`` / ``bf16`` / ...).  ``space`` is ``meta['space']``
    (``DRAM`` / ``Scratchpad`` / ``Local``) from the bufferize pass.  Shapes
    come from the node's ShapeProp ``value`` or, inside loop bodies, the
    exported ``meta['val']``.
    """
    val = getattr(node, "value", None)
    if not isinstance(val, torch.Tensor):
        val = node.meta.get("val")
    if not isinstance(val, torch.Tensor):
        return ""
    custom = node.meta.get("dtype")
    dtype = (
        custom
        if isinstance(custom, str)
        else _DTYPE_SHORT.get(val.dtype, str(val.dtype).replace("torch.", ""))
    )
    dims = "x".join(str(int(d)) for d in val.shape)
    ty = f"{dims}x{dtype}" if dims else dtype  # 0-D scalar -> just the dtype
    space = node.meta.get("space")
    return f"<{ty}, {space}>" if space else f"<{ty}>"


def _fmt_arg(a):
    if isinstance(a, torch.fx.Node):
        # Annotate every tensor argument with its ``<shape×dtype, space>`` so a
        # DMA's buffers are legible inline (e.g. ``async_load(src<…,DRAM>,
        # dst<…,Scratchpad>)``); scalar / index args (``_type_str`` empty)
        # print as the bare name.
        return f"{a.name}{_type_str(a)}"
    if isinstance(a, (list, tuple)):
        return "[" + ", ".join(_fmt_arg(x) for x in a) + "]"
    return repr(a)


def _print_loop(
    node, gm, named, lines: List[str], indent: int, pad: str
) -> None:
    """
    Print a while_loop in scf.for-like form, binding each loop-body argument to
    the value it receives so the dataflow across the loop boundary is explicit:

        while_loop = loop trip=N carried(arg0_1 = 0, arg1_1 = empty) \
                     extra(arg2_1 = x) {
          <body>
        }
    """
    body_t = str(node.args[1].target)
    body_mod = named.get(body_t) or getattr(gm, body_t, None)
    carried = list(node.args[2]) if len(node.args) > 2 else []
    extra = list(node.args[3]) if len(node.args) > 3 else []
    phs = (
        [n for n in body_mod.graph.nodes if n.op == "placeholder"]
        if isinstance(body_mod, GraphModule)
        else []
    )

    def _bindings(ph_list, src_list):
        # Annotate only the bound placeholder (LHS); the source (RHS) is a node
        # already defined and annotated above, so printing it bare (just its
        # name) avoids the noise.
        return ", ".join(
            f"{ph.name}{_type_str(ph)} = {src}"
            for ph, src in zip(ph_list, src_list)
        )

    header = (
        f"{pad}{node.name} = loop{_trip_str(node)} "
        f"carried({_bindings(phs[:len(carried)], carried)})"
    )
    if extra:
        header += f" extra({_bindings(phs[len(carried):], extra)})"
    lines.append(header + " {")
    if isinstance(body_mod, GraphModule):
        _print_graph(body_mod, lines, indent + 1, skip_placeholders=True)
    lines.append(f"{pad}}}")


def _print_cond(
    node, gm, named, lines: List[str], indent: int, pad: str
) -> None:
    """Print a ``torch.cond`` in MLIR ``scf.if`` form — both branch regions
    descended into, operands bound to each branch's placeholders, the branch
    output rendered as ``yield``:

        cond = if pred (b_arg0 = src0, ...) {
          <true region>
          yield <true results>
        } else (b_arg0 = src0, ...) {
          <false region>
          yield <false results>
        }

    Only the result slots the enclosing graph reads back are yielded.  A branch
    that just writes buffers still has to return *something* to ``torch.cond``,
    and that placeholder value (the ``0`` a guard branch returns) is dead — so
    such a branch prints no ``yield`` at all.  A guard's false branch is then
    left with nothing to print, and its ``else`` region is dropped entirely.
    """
    pred = _fmt_arg(node.args[0])
    operands = list(node.args[3]) if len(node.args) > 3 else []

    def _branch(graph_arg):
        mod = named.get(str(graph_arg.target)) or getattr(
            gm, str(graph_arg.target), None
        )
        phs = (
            [n for n in mod.graph.nodes if n.op == "placeholder"]
            if isinstance(mod, GraphModule)
            else []
        )
        binds = ", ".join(
            f"{ph.name}{_type_str(ph)} = {src}"
            for ph, src in zip(phs, operands)
        )
        return mod, binds

    true_mod, true_binds = _branch(node.args[1])
    false_mod, false_binds = _branch(node.args[2])

    getitems = [u for u in node.users if u.target is operator.getitem]
    if len(getitems) < len(node.users):
        # A user reading the result tuple whole keeps every slot live.
        live = list(range(len(_outputs_of(true_mod))))
    else:
        live = sorted({g.args[1] for g in getitems if g.users})

    def _render_branch(mod) -> List[str]:
        body: List[str] = []
        if not isinstance(mod, GraphModule):
            return body
        _print_graph(
            mod, body, indent + 1, skip_placeholders=True, terminator=None
        )
        if live:
            results = _outputs_of(mod)
            body.append(f"{pad}  yield {_fmt_arg([results[i] for i in live])}")
        return body

    lines.append(
        f"{pad}{node.name}{_type_str(node)} = if {pred} ({true_binds}) {{"
    )
    lines.extend(_render_branch(true_mod))
    if false_body := _render_branch(false_mod):
        lines.append(f"{pad}}} else ({false_binds}) {{")
        lines.extend(false_body)
    lines.append(f"{pad}}}")


def _print_region(
    node, result: str, gm, named, lines: List[str], indent: int, pad: str
) -> None:
    """Print a ``voyager.commit`` or ``with_scratch`` in region form — the
    body descended into like a ``cond`` branch, its operands bound to the body
    placeholders and the waits per unit and the ``post`` counter, or the
    scratch regions, shown on the header:

        commit = commit deps={matrix: [(c<i64>, thr), ..], vector: [..]}
            post=c<i64> (b_arg0 = src0, ...) {
          <body>
          return <results>
        }
        with_scratch = with_scratch scratch={max=.., sum=..} (...) { ... }

    A region that only writes buffers still has to return something (an empty
    list), which nothing downstream reads — so the ``return`` is printed only
    when the enclosing graph reads the region's result.
    """
    subgraph, operands = node.args[0], list(node.args[1:])
    mod = named.get(str(subgraph.target)) or getattr(
        gm, str(subgraph.target), None
    )
    phs = (
        [n for n in mod.graph.nodes if n.op == "placeholder"]
        if isinstance(mod, GraphModule)
        else []
    )
    binds = ", ".join(
        f"{ph.name}{_type_str(ph)} = {src}" for ph, src in zip(phs, operands)
    )
    if node.target is COMMIT:
        keyword = "commit"
        groups = []
        for unit, waits in (node.kwargs.get("dependencies") or {}).items():
            if waits:
                pairs = ", ".join(
                    f"({_fmt_arg(c)}, {_fmt_arg(t)})" for c, t in waits
                )
                groups.append(f"{unit}: [{pairs}]")
        tags = f"deps={{{', '.join(groups)}}}"
        post = node.kwargs.get("post", None)
        if post is not None:
            tags += f" post={_fmt_arg(post)}"
    else:
        keyword = "with_scratch"
        regions = ", ".join(
            f"{k}={_fmt_arg(v)}" for k, v in node.kwargs["scratch"].items()
        )
        tags = f"scratch={{{regions}}}"
    read = any(
        user.target is not operator.getitem or user.users for user in node.users
    )
    lines.append(f"{pad}{result} = {keyword} {tags} ({binds}) {{")
    if isinstance(mod, GraphModule):
        _print_graph(
            mod,
            lines,
            indent + 1,
            skip_placeholders=True,
            terminator="return" if read else None,
        )
    lines.append(f"{pad}}}")


def _destination_folds(gm: GraphModule):
    """Which ops of ``gm`` print their destinations as their results?

    Destination passing gives each result one ``voyager.insert``.  The printer
    writes that store's destination on the producer's left side
    (``dst<..> = aten::div(..)``, or ``a<..>, b<..> = op(..)`` for an op with
    several results) and prints neither the insert nor the ``getitem`` it
    reads.  An op folds when it is an op, a fused group or a region of
    ``gm``, every result it hands out is stored by one insert that nothing
    reads, its leading results are the stored ones, and each destination is
    defined before the op; any other store prints as an ``insert``.

    Returns:
        The folded ops, each mapped to its destinations in result order, and
        the set of inserts and ``getitem`` nodes the folds hide.
    """
    position = {node: i for i, node in enumerate(gm.graph.nodes)}
    # producer -> {result index (None: its only result): (insert, value read)}
    stores: Dict[Node, Dict[Optional[int], tuple]] = {}
    for node in gm.graph.nodes:
        if node.target is not _INSERT or node.users:
            continue
        source = node.args[0]
        if not isinstance(source, Node) or list(source.users) != [node]:
            continue
        producer, index = source, None
        if source.target is operator.getitem:
            producer, index = source.args[0], source.args[1]
        stores.setdefault(producer, {})[index] = (node, source)

    folds: Dict[Node, List[Node]] = {}
    hidden = set()
    for producer, by_index in stores.items():
        if (
            producer not in position
            or producer.op not in ("call_function", "call_module")
            or producer.target in (WHILE_LOOP, COND, _ALLOC, _SUBVIEW)
            or is_nop(producer)
        ):
            continue
        reads = {source for _, source in by_index.values()}
        if None not in by_index and (
            sorted(by_index) != list(range(len(by_index)))
            or set(producer.users) != reads
        ):
            continue
        # A directly stored op has one key, None, so the sort compares ints.
        destinations = [by_index[i][0].args[1] for i in sorted(by_index)]
        if any(position.get(d, -1) > position[producer] for d in destinations):
            continue
        folds[producer] = destinations
        hidden.update(node for node, _ in by_index.values())
        hidden.update(reads - {producer})
    return folds, hidden


def _print_graph(
    gm: GraphModule,
    lines: List[str],
    indent: int,
    skip_placeholders: bool = False,
    terminator: Optional[str] = "return",
) -> None:
    """Render ``gm``'s nodes into ``lines``.  ``terminator`` is the keyword the
    output node prints with, or ``None`` to drop it — a ``cond`` branch prints
    its own ``yield``, over the live result slots only."""
    pad = "  " * indent
    named = dict(gm.named_modules())
    folds, hidden = _destination_folds(gm)

    def _result(node) -> str:
        if node in folds:
            return ", ".join(_fmt_arg(d) for d in folds[node])
        return f"{node.name}{_type_str(node)}"

    for node in gm.graph.nodes:
        if node in hidden:
            continue
        if node.op == "placeholder":
            # while_loop body placeholders are bound in the loop header
            # (scf.for-style iter_args), so they are skipped here.
            if not skip_placeholders:
                lines.append(f"{pad}arg {node.name}{_type_str(node)}")
            continue
        if node.op == "output":
            if terminator is not None:
                lines.append(f"{pad}{terminator} {_fmt_arg(node.args[0])}")
            continue
        if node.op == "get_attr":
            sub = getattr(gm, str(node.target), None)
            if isinstance(sub, GraphModule):
                continue  # printed at the while_loop use-site
            lines.append(
                f"{pad}{node.name}{_type_str(node)} = get_attr {node.target}"
            )
            continue

        if node.op == "call_function" and node.target is WHILE_LOOP:
            _print_loop(node, gm, named, lines, indent, pad)
            continue

        if node.op == "call_function" and node.target is COND:
            _print_cond(node, gm, named, lines, indent, pad)
            continue

        if node.op == "call_function" and node.target in (COMMIT, WITH_SCRATCH):
            _print_region(node, _result(node), gm, named, lines, indent, pad)
            continue

        if node.op == "call_module":
            # A fused submodule: just a braced block labelled by the node name
            # (its placeholders reuse their source-node names, so the body ops
            # read directly against the outer nodes — no ``arg`` lines, and the
            # ``= fused <target>`` tag only repeats the node name).
            sub = named.get(str(node.target))
            lines.append(f"{pad}{_result(node)} = fused {{")
            if isinstance(sub, GraphModule):
                _print_graph(sub, lines, indent + 1, skip_placeholders=True)
            lines.append(f"{pad}}}")
            continue

        parts = [_fmt_arg(a) for a in node.args]
        parts += [f"{k}={_fmt_arg(v)}" for k, v in node.kwargs.items()]
        lines.append(
            f"{pad}{_result(node)} = "
            f"{_target_name(node.target)}({', '.join(parts)})"
        )


def print_bufferized_graph(model: GraphModule, to_string: bool = False):
    """
    Print (or return) an indented textual rendering of a bufferized FX graph,
    descending into ``while_loop`` bodies and fused ``call_module`` submodules.
    A ``voyager.insert`` prints as its producer's result
    (``_destination_folds``).
    """
    lines: List[str] = ["graph {"]
    _print_graph(model, lines, 1)
    lines.append("}")
    text = "\n".join(lines)
    if to_string:
        return text
    print(text)
    return text
