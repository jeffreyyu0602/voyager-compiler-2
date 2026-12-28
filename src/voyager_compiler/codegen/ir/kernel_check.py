"""The ``--debug`` check of a compiled program, kernel by kernel."""

import operator

import torch

from voyager_compiler.codegen.bufferize.kernel_check import (
    OUTLIER_MATRIX,
    ROUNDED_LIMIT,
    grade,
    outlier_matrix,
    record_kernel_values,
    rounding_limit,
    sums_too_large,
)
from voyager_compiler.codegen.bufferize.rounded_once import (
    rounded_once_kernels,
)
from voyager_compiler.timing import tallied

_OUTLIER_QUANTIZE = torch.ops.quantized_ops.quantize_mx_outlier.default
# The results of an outlier quantize that are its sparse matrix: the data,
# the columns and the row pointers.
_SPARSE_RESULTS = _DATA, _COLUMNS, _POINTERS = (0, 1, 2)
# By result of a block quantize that is codes, the result with their scales:
# without and with outliers.
_SCALES_OF_CODES = {1: 0, 4: 3}


def _sparse_part(node):
    """Which array of a sparse matrix ``node`` picks from the outlier quantize
    that packs it (``_SPARSE_RESULTS``); None for any other node."""
    is_part = (
        node.target is operator.getitem
        and node.args[0].target is _OUTLIER_QUANTIZE
        and node.args[1] in _SPARSE_RESULTS
    )
    return node.args[1] if is_part else None


def _as_quantized(one, held):
    """What a kernel gives (``Shared``), as the block quantize that made it
    gave it; as it is if none did."""
    if (made := one.quantized) is None:
        return held.reshape(one.fused_shape)
    places = torch.arange(held.numel()).reshape(made.shape)
    for shape, order in made.moves:
        places = (
            places.permute(order) if shape is None else places.reshape(shape)
        )
    ordered = torch.empty_like(held).flatten()
    ordered[places.flatten()] = held.flatten()
    return ordered.reshape(made.shape)


def _scales_of(codes, gives):
    """Among what a kernel gives (``Shared``), the scales of these codes, or
    None."""
    made = codes.quantized
    if made is None or made.result not in _SCALES_OF_CODES:
        return None
    wanted = made.op, _SCALES_OF_CODES[made.result]
    for one in gives:
        own = one.quantized
        if own is not None and (own.op, own.result) == wanted:
            return one
    return None


class KernelCheck:
    """Runs the graph once, then each compiled kernel alone on the values its
    operands have there, and grades its results against the graph's.

    What a kernel gives in an order that only the chip has is graded against
    the kernel's ops, run on the same operands.

    Args:
        model: The graph that is compiled, its deferred constants installed.
        inputs: Its flat inputs, real tensors.

    Attributes:
        values: What the graph computed, and the grades (``KernelValues``).
    """

    def __init__(self, model, inputs):
        self.values = record_kernel_values(model, inputs)
        self.values.overflows = sums_too_large(self.values.values)
        # By name, what kernels give that no node of the graph has.
        self._own = {}

    def grade(self, compiled, untiled, boundaries, nodes):
        """Grades every kernel, and drops the values of the graph.

        Args:
            compiled: The program (``Compiled``).
            untiled: The same with each kernel as its ops (``Compiled``).
            boundaries: That of each kernel, first to last (``Boundary``,
                ``codegen/fusion/commit.rs``).
            nodes: By name of a value, the node it stands for.
        """
        tables = {}
        for boundary in boundaries:
            kernel = boundary.kernel
            with tallied("debug: kernel check", kernel):
                # The graph has none for a weight that an earlier program
                # joined.
                reads = [
                    read
                    for read in boundary.reads
                    if read.value in nodes or not read.is_parameter
                ]
                known = nodes.keys() | self._own.keys()
                lacks = {read.value for read in reads} - known
                if lacks:
                    why = f"the graph has no {', '.join(sorted(lacks))}"
                    self.values.unchecked.append((kernel, why))
                    continue
                # Of the names of one result, one that the graph has.
                gives = {}
                for one in sorted(
                    boundary.gives, key=lambda one: one.value in nodes
                ):
                    gives[one.result] = one
                gives = [gives[result] for result in sorted(gives)]
                given = {
                    read.place: self._operand(read.value, nodes, read.shape)
                    for read in reads
                }
                places = [one.place for one in gives]
                with torch.no_grad(), rounded_once_kernels():
                    found, table = compiled.run_kernel(
                        kernel, given, places, tables
                    )
                wanted = self._wanted(kernel, reads, gives, untiled, nodes)
                by_result = {
                    one.result: want for one, want in zip(gives, wanted)
                }
                for one in boundary.gives:
                    if one.value not in nodes:
                        self._own[one.value] = by_result[one.result]
                graded = len(self.values.grades)
                self._grade_results(
                    kernel, reads, gives, wanted, found, table, nodes
                )
            if len(self.values.grades) == graded:
                why = "it gives no tensor of the graph"
                self.values.unchecked.append((kernel, why))
        self.values.values.clear()
        self.values.before_writes.clear()

    def _operand(self, value, nodes, shape):
        """A copy, as a kernel may write into what it is given."""
        if value in nodes:
            return self._value(nodes[value], shape)
        return self._own[value].clone().reshape(shape)

    def _value(self, node, shape):
        """What ``node`` held before the graph ran, or else in the run, as a
        copy in ``shape``: a kernel may write into what it is given."""
        before = self.values.before_writes.get(node)
        value = self.values.values[node] if before is None else before
        if _sparse_part(node) == _POINTERS:
            # They lie as the kernel that packed the matrix left them.
            return value.clone()
        return value.clone().reshape(shape)

    def _wanted(self, kernel, reads, gives, untiled, nodes):
        """What a kernel should give: what the graph has, else what its ops
        give."""
        own = [one for one in gives if one.value not in nodes]
        computed = {}
        if own:
            given = {
                read.fused: self._operand(read.value, nodes, read.fused_shape)
                for read in reads
            }
            names = [one.fused for one in own]
            with torch.no_grad(), rounded_once_kernels():
                results, _ = untiled.run_kernel(kernel, given, names, {})
            computed = dict(zip(names, results))
        return [
            (
                self.values.values[nodes[one.value]]
                if one.value in nodes
                else computed[one.fused]
            )
            for one in gives
        ]

    def _grade_results(self, kernel, reads, gives, wanted, found, table, nodes):
        named = [nodes.get(one.value) for one in gives]
        operands = [nodes.get(read.value) for read in reads]
        limit = rounding_limit(filter(None, [*operands, *named]))
        for want, node in zip(wanted, named):
            if node is None and want.dtype != torch.float32:
                limit = ROUNDED_LIMIT
        # The arrays of a sparse matrix are graded as that matrix.
        sparse = {
            _sparse_part(node): (node, got)
            for node, got in zip(named, found)
            if node is not None and _sparse_part(node) is not None
        }
        if sparse:
            result = self._grade_sparse(sparse, limit, table)
            self.values.grades.append((kernel, 0, result))
        pairs = {
            one: (
                _as_quantized(one, want),
                _as_quantized(one, got.reshape(want.shape)),
            )
            for one, node, want, got in zip(gives, named, wanted, found)
            if isinstance(want, torch.Tensor)
            and (node is None or _sparse_part(node) is None)
        }
        scales = {one: _scales_of(one, pairs) for one in pairs}
        for index, (one, (want, got)) in enumerate(pairs.items()):
            # Codes are graded times their scales, which grades these too.
            if one in scales.values():
                continue
            node = nodes.get(one.value)
            stored = None if node is None else node.meta.get("dtype")
            dtype = want.dtype if stored is None else stored
            own = None
            if scales[one] is not None:
                own = *pairs[scales[one]], one.quantized.block_size
            result = grade(want, got, dtype, limit, own)
            self.values.grades.append((kernel, index, result))

    def _grade_sparse(self, sparse, limit, table):
        """The grade of the matrix whose arrays are ``sparse``, by part the
        node and what a compiled kernel stores: that in blocks, the graph as
        one."""
        nodes, got = zip(*(sparse[part] for part in _SPARSE_RESULTS))
        want = [self.values.values[node] for node in nodes]
        quantized = nodes[0].args[0].args[0]
        columns = quantized.value.shape[-1]
        shapes = [tuple(node.value.shape) for node in nodes]
        # The kernel has some for each slice of the reduction.
        shapes[2] = (*shapes[2][:-1], -1, shapes[2][-1])
        got = [array.reshape(shape) for array, shape in zip(got, shapes)]
        # What reads the matrix finds its entries where this kernel put them.
        self.values.values.update(zip(nodes, got))
        one_block = torch.zeros(*want[0].shape[:-1], 1, 1, dtype=torch.int64)
        want[2] = want[2].unsqueeze(-2)
        return grade(
            outlier_matrix(*want, one_block, columns),
            outlier_matrix(*got, table, columns),
            OUTLIER_MATRIX,
            limit,
        )
