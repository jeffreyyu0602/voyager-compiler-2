"""The data the host program (``program.py``) moves, and its price.

A host statement that only names an HBM tensor's elements anew -- a window,
a view, a reshape of a contiguous tensor, a permute read by another view --
moves nothing.  One that writes data does: an op whose result is new
storage (a reshape of a permuted tensor, a ``cat``, a ``clone``, a pad, a
cast), a copy into a tensor (``copy_``, ``index_put_``), a kernel argument
that is not contiguous, which the program hands to the kernel as a
contiguous copy, and a program output that is not contiguous: the traced
step is one XLA graph, whose outputs are dense, so the device copies it.
Which statement moves what is found by running the host statements on meta
tensors, so torch's own view rules decide it.

Each move is priced as the on-chip move of the same bytes would cost: one
DMA from HBM to HBM whose rows are the move's runs, the elements contiguous
in both its source and its result (``TrainiumModel.dma_ns``), or, when the
runs are single elements, TensorE transposing it through PSUM, whichever is
faster (``move_ns``).
"""

import math
import operator

import torch

from voyager_compiler.codegen.node_info import is_kernel_node, is_read_in_place

from ..hardware import half_bank_blocks

SUBVIEW = torch.ops.voyager.subview.default
INSERT = torch.ops.voyager.insert.default
# The width in elements of a row the TensorE route loads and stores: a
# tile's row of whole 128-row blocks, as a vector kernel's chunk holds.
TRANSPOSE_ROW_ELEMENTS = 512


def contiguous_run(tensor) -> int:
    """The elements of ``tensor`` that lie one after another in memory at
    its end: its trailing dims while each is laid right inside the next."""
    run, expected = 1, 1
    for size, stride in zip(reversed(tensor.shape), reversed(tensor.stride())):
        if size == 1:
            continue
        if stride != expected:
            break
        run *= size
        expected *= size
    return run


def move_ns(model, elements, bits, run):
    """``(route, ns)``: the faster on-chip way to move ``elements`` of
    ``bits``-wide data whose runs are ``run`` elements long.  ``"dma"``
    moves each run as a row of one HBM-to-HBM DMA; ``"tensor"``, for runs of
    single elements, loads the data in rows of ``TRANSPOSE_ROW_ELEMENTS``,
    transposes each 128 x 128 block on TensorE into PSUM, copies half a bank
    of blocks out at a time on VectorE and stores it, the engines
    overlapping."""
    config = model.config
    rows = math.ceil(elements / run)
    dma = model.dma_ns(rows, run, bits)
    if run > 1:
        return "dma", dma
    p = config.partitions
    blocks = math.ceil(elements / (p * p))
    rate = config.fp32_transpose_rate if bits > 16 else 1
    tensor = blocks * (p / rate + config.tensor_overhead_cycles)
    per_copy = half_bank_blocks(config, bits)
    vector = math.ceil(blocks / per_copy) * model.engine_ns(
        "vector", per_copy * p, bits
    )
    wide = math.ceil(elements / TRANSPOSE_ROW_ELEMENTS)
    moved = 2 * model.dma_ns(wide, TRANSPOSE_ROW_ELEMENTS, bits)
    transposed = max(tensor / config.frequency, vector, moved)
    return ("tensor", transposed) if transposed < dma else ("dma", dma)


def _meta(value):
    """A contiguous meta tensor of ``value``'s shape and dtype."""
    return torch.empty(value.shape, dtype=value.dtype, device="meta")


def _bytes(tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _tensors(args):
    """The tensors among ``args``, in lists too."""
    found = []
    for a in args:
        if isinstance(a, torch.Tensor):
            found.append(a)
        elif isinstance(a, (list, tuple)):
            found += _tensors(a)
    return found


def _names_anew(result, args) -> bool:
    """Whether ``result`` is a view of one of ``args``: the same storage,
    so making it moved nothing (an ``_unsafe_view`` included)."""
    storage = result.untyped_storage()._cdata
    return any(x.untyped_storage()._cdata == storage for x in _tensors(args))


def _window(src, offsets, sizes, strides, squeeze):
    """``voyager.subview``'s window of meta tensor ``src``."""
    index = tuple(
        start if d in squeeze else slice(start, start + size * stride, stride)
        for d, (start, size, stride) in enumerate(zip(offsets, sizes, strides))
    )
    return src[index]


def _written_runs(node, args, result):
    """``(bytes, run)`` of each part of new storage ``result`` that host op
    ``node`` writes from meta ``args``: a ``cat``'s pieces apart, each run
    the shorter of its piece's and the piece's block on the cat's dim;
    any other op's whole result at the shortest run of the tensors it
    reads, cut where a pad starts its fill."""
    if node.target is torch.ops.aten.cat.default:
        dim = args[1] if len(args) > 1 else node.kwargs.get("dim", 0)
        return [
            (
                _bytes(piece),
                min(
                    contiguous_run(piece),
                    math.prod(piece.shape[dim % piece.dim() :]),
                ),
            )
            for piece in args[0]
            if piece.numel()
        ]
    inputs = _tensors(args)
    run = min((contiguous_run(x) for x in inputs), default=result.numel())
    if node.target is torch.ops.aten.constant_pad_nd.default:
        source, pad = args[0], args[1]
        padded = [
            source.dim() - 1 - i // 2 for i, p in enumerate(pad) if p != 0
        ]
        if padded:
            run = min(run, math.prod(source.shape[max(padded) :]))
    return [(_bytes(result), max(1, min(run, result.numel())))]


class HostMoves:
    """The moves of a host program, found as ``emit`` writes its steps.

    Args:
        model: The core's ``TrainiumModel``, which prices each move.
    """

    def __init__(self, model):
        self.model = model
        # Each program tensor's meta value, by its name in ``program.py``.
        self.values = {}
        self.moves = []
        self.handed = set()

    def _value(self, node):
        if node.name not in self.values:
            self.values[node.name] = _meta(node.value)
        return self.values[node.name]

    def _add(self, name, what, tensor_bytes, bits, run):
        elements = tensor_bytes * 8 // bits
        route, ns = move_ns(self.model, elements, bits, run)
        self.moves.append(
            {
                "name": name,
                "op": what,
                "bytes": tensor_bytes,
                "run_bytes": run * bits // 8,
                "route": route,
                "s": ns * 1e-9,
            }
        )

    def fresh(self, name, node):
        """Program tensor ``name`` of ``node`` is new contiguous storage: an
        allocation, a kernel's result."""
        self.values[name] = _meta(node.value)

    def written_back(self, tensor, result):
        """The program copies kernel result ``result`` back into program
        tensor ``tensor``, which the kernel stored into a copy of
        (``KernelWriter._write_into_argument``): the whole tensor, one
        contiguous run."""
        value = self.values[result]
        bits = value.element_size() * 8
        self._add(tensor, "copy_", _bytes(value), bits, value.numel())

    def host(self, node):
        """Host statement ``node``: record its meta result and any data it
        writes."""
        target = node.target

        def value(a):
            if isinstance(a, torch.fx.Node):
                return self._value(a)
            if isinstance(a, (list, tuple)):
                return type(a)(value(x) for x in a)
            return a

        args = [value(a) for a in node.args]
        kwargs = {k: value(v) for k, v in node.kwargs.items()}
        if target is SUBVIEW:
            src, offsets, sizes, strides, *rest = args
            squeeze = rest[0] if rest else kwargs.get("squeeze_dim")
            self.values[node.name] = _window(
                src, offsets, sizes, strides, list(squeeze or ())
            )
            return
        if target is INSERT:
            src, dst = args[:2]
            run = min(contiguous_run(src), contiguous_run(dst))
            self._add(
                node.name, "copy_", _bytes(src), src.element_size() * 8, run
            )
            self.values[node.name] = dst
            return
        if target is operator.getitem:
            self.values[node.name] = args[0][args[1]]
            return
        try:
            result = target(*args, **kwargs)
        except (NotImplementedError, RuntimeError):
            # An op with no meta kernel writes its whole result.
            result = _meta(node.value)
            self.values[node.name] = result
            bits = result.element_size() * 8
            self._add(
                node.name, str(target), _bytes(result), bits, result.numel()
            )
            return
        self.values[node.name] = result
        if not isinstance(result, torch.Tensor):
            return
        schema = getattr(target, "_schema", None)
        written = [
            i
            for i, a in enumerate(schema.arguments if schema else ())
            if a.alias_info is not None and a.alias_info.is_write
        ]
        name = getattr(target, "__name__", str(target)).split(".")[0]
        bits = result.element_size() * 8
        if written:
            # An in-place write: its source's elements into the tensor.
            source = args[2] if name.startswith("index_put") else args[-1]
            if not isinstance(source, torch.Tensor):
                source = result
            row = (
                math.prod(result.shape[len(args[1]) :])
                if name.startswith("index_put")
                else contiguous_run(source)
            )
            run = max(1, min(row, contiguous_run(result)))
            bits = source.element_size() * 8
            self._add(node.name, name, _bytes(source), bits, run)
            return
        if _names_anew(result, args):
            return
        for size, run in _written_runs(node, args, result):
            self._add(node.name, name, size, bits, max(1, run))

    def alias(self, name, tensor):
        """Program name ``name`` names program tensor ``tensor`` as a step
        left it."""
        if tensor in self.values:
            self.values[name] = self.values[tensor]

    def kernel(self, names, nodes):
        """A kernel reads program tensors ``names`` (of ``nodes``): each one
        not contiguous is handed to it as a contiguous copy, made once."""
        for name, node in zip(names, nodes):
            tensor = self.values.get(name)
            if tensor is None or name in self.handed:
                continue
            if tensor.numel() > 1 and not tensor.is_contiguous():
                self.handed.add(name)
                bits = tensor.element_size() * 8
                run = contiguous_run(tensor)
                self._add(name, "contiguous", _bytes(tensor), bits, run)

    def returned(self, names):
        """The program returns tensors ``names``: each one not contiguous
        is copied into a dense output (``"output"``)."""
        for name in names:
            tensor = self.values.get(name)
            if tensor is None or tensor.numel() <= 1:
                continue
            if not tensor.is_contiguous():
                bits = tensor.element_size() * 8
                run = contiguous_run(tensor)
                self._add(name, "output", _bytes(tensor), bits, run)


def host_copy_moves(model, node):
    """The moves host op ``node`` makes when it stays outside every kernel,
    as ``HostMoves`` records them: the host ops ahead of it that are no
    kernel and pick no result (a ``getitem``) are run first, so it reads
    their values as the program holds them (a view's strides), then its own
    statement, and, when a kernel reads it, the contiguous copy the kernel
    is handed of a value that is not contiguous and is no window it reads
    in place (``HostMoves.kernel``, ``is_read_in_place``), and,
    when the program returns it, the dense output it is copied into when it
    is not contiguous (``HostMoves.returned``).

    Args:
        model: The core's ``TrainiumModel``, which prices each move.
        node: The host op, in a graph not yet bufferized.

    Returns:
        Its moves, each a dict of ``HostMoves.moves``.
    """
    moves = HostMoves(model)
    _run_ahead(moves, node, set())
    count = len(moves.moves)
    moves.host(node)
    # A kernel reads a window read in place by address, with no copy.
    if not is_read_in_place(node) and any(
        is_kernel_node(user) for user in node.users
    ):
        moves.kernel([node.name], [node])
    if any(user.op == "output" for user in node.users):
        moves.returned([node.name])
    return moves.moves[count:]


def _run_ahead(moves, node, done):
    """Run the host ops ``node`` reads, directly or through others, that
    are no kernel and pick no result, operands first, on ``moves``."""
    for source in node.all_input_nodes:
        if (
            source in done
            or source.op != "call_function"
            or source.target is operator.getitem
            or is_kernel_node(source)
        ):
            continue
        done.add(source)
        _run_ahead(moves, source, done)
        moves.host(source)
