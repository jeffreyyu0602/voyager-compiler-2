"""Runs a compiled program on tensors.

Rust (``run.rs``) walks the loops, computes the indices and copies between
buffers and tiles. PyTorch computes the ops, one call per pass, here.
"""

import operator

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

from voyager_compiler.codegen.bufferize.utils import collect_codebook_nodes
from voyager_compiler.shape_prop import fetch_attr, written_buffers


class Compiled:
    """A compiled program, to be run in place of the module it came from.

    Args:
        program: The program and the nests of its kernels (``Compiled``,
            ``run.rs``).
        module: The module that stores the weights.
    """

    def __init__(self, program, module):
        self.program = program
        self.module = module

    @property
    def kernels(self):
        """The names of the kernels that can run alone."""
        return self.program.kernels

    def tables(self, kernel):
        """The kernels whose block tables ``kernel`` takes behind its
        inputs."""
        return self.program.tables(kernel)

    def run(self, inputs, kernel=None, seen=None):
        """What the program computes.

        Args:
            inputs: Its tensors, in the order it takes them.
            kernel: The kernel to run alone, on its own inputs; None runs the
                whole program.
            seen: Called behind each op that PyTorch runs, with the tensors by
                name that a dump keeps of it, and whether it made them as
                buffers that later ops fill.

        Returns:
            The results as a flat list.
        """
        given = [*inputs, *self._weights(kernel).values()]
        # Rust reads and writes the memory of the CPU.
        held = [t.cpu() if isinstance(t, torch.Tensor) else t for t in given]
        walk = self.program.start(
            kernel, [_told(value) for value in held], seen is not None
        )
        calls = {}
        made = []
        while (asked := walk.next(made)) is not None:
            op, operands = asked
            if op not in calls:
                call = walk.call()
                calls[op] = _function(call), call
            function, call = calls[op]
            operands = [_tensor(operand) for operand in operands]
            results = function(*operands)
            if seen is not None:
                names_read, names_made = call["names"]
                values = {
                    **dict(zip(names_read, operands)),
                    **dict(zip(names_made, results)),
                }
                seen(values, call["buffer"])
            made = [_told(result) for result in results]
        for value, copy in zip(given, held):
            if copy is not value:
                value.copy_(copy)
        return [_tensor(result) for result in walk.results()]

    def _weights(self, kernel=None):
        """By name, the tensors a run is given behind its inputs: those of the
        module, and those a nest brings along (``Contents``,
        ``program.rs``)."""

        def tensor(stored):
            if isinstance(stored, str):
                return fetch_attr(self.module, stored)
            shape, dtype, fill, more_keys = stored
            filled = torch.full(shape, fill, dtype=getattr(torch, dtype))
            if more_keys is not None:
                rows = shape[-2]
                for i, tile in enumerate(filled, 1):
                    tile.triu_(i * more_keys - rows + 1)
            return filled

        weights = self.program.weights(kernel)
        return {name: tensor(stored) for name, stored in weights}

    def dump_tensors(self, inputs, directory):
        """Runs the program and writes its tensors to ``directory``, as float32
        in ``<name>.bin``: the inputs, the weights and the buffers in DRAM as
        the program leaves them, and what each pass and each op of the CPU
        reads and makes on the first step it runs on.  The buffers of the
        module that the program writes are put back."""
        directory.mkdir(exist_ok=True)
        written = [
            fetch_attr(self.module, path)
            for path in written_buffers(self.module.graph)
        ]
        # It names the branches of a condition too.
        before = [
            (buffer, buffer.clone())
            for buffer in written
            if isinstance(buffer, torch.Tensor)
        ]
        # The tables of a dtype's codes are no tensors of the model.
        tables = {
            node.name
            for node in collect_codebook_nodes(self.module)
            if "qmap" in node.name
        }
        buffers = {}
        saved = set()

        def save(name, value):
            if isinstance(value, torch.Tensor) and name not in tables:
                value = value.detach().contiguous().float().numpy()
                value.tofile(directory / f"{name}.bin")

        def seen(values, are_buffers):
            if are_buffers:
                buffers.update(values)
                return
            for name in values.keys() - saved:
                save(name, values[name])
            saved.update(values)

        with torch.no_grad():
            self.run(inputs, seen=seen)
        nodes = self.module.graph.find_nodes(op="placeholder")
        given = dict(zip([node.name for node in nodes], inputs))
        for name, value in {**given, **self._weights(), **buffers}.items():
            save(name, value)
        for buffer, value in before:
            buffer.copy_(value)

    def as_module(self):
        """A module that takes and gives what ``module`` does and runs the
        program."""
        graph = torch.fx.Graph()
        inputs = [
            graph.create_node("placeholder", node.target, node.args)
            for node in self.module.graph.find_nodes(op="placeholder")
        ]
        results = graph.call_function(self.run, (inputs,))
        (outputs,) = self.module.graph.output_node().args
        outputs, spec = tree_flatten(outputs)
        outputs = [
            graph.call_function(operator.getitem, (results, i))
            for i in range(len(outputs))
        ]
        graph.output(tree_unflatten(outputs, spec))
        graph.set_codegen(self.module.graph._codegen)
        return torch.fx.GraphModule({}, graph)


def _told(value):
    """A tensor as Rust reads its memory; a number as it is."""
    if not isinstance(value, torch.Tensor):
        return value
    return (
        value,
        value.data_ptr(),
        value.itemsize,
        value.shape,
        value.stride(),
    )


def _tensor(operand):
    """The part of a tensor that Rust names, or the operand itself."""
    if not isinstance(operand, tuple):
        return operand
    tensor, start, shape, strides = operand
    return tensor.as_strided(shape, strides, tensor.storage_offset() + start)


def _function(call):
    """What PyTorch runs for one op (``Call``, ``run.rs``) as a function from
    the tensors it reads to the tuple of its results."""
    graph = torch.fx.Graph()
    values = {v: graph.placeholder(f"read_{v}") for v in call["reads"]}
    for op in call["ops"]:
        namespace, name, overload = op["target"].split(".")
        target = getattr(getattr(getattr(torch.ops, namespace), name), overload)
        made = graph.call_function(
            target,
            tuple(torch_argument(arg, values) for arg in op["args"]),
            {key: torch_argument(arg, values) for key, arg in op["kwargs"]},
        )
        returns = target._schema.returns
        views = any(
            r.alias_info is not None and not r.alias_info.is_write
            for r in returns
        )
        if len(returns) > 1 or any(
            isinstance(r.type, torch.ListType) for r in returns
        ):
            made = [
                graph.call_function(operator.getitem, (made, i))
                for i in range(len(op["makes"]))
            ]
        else:
            made = [made]
        if call["copies"] and views:
            made = [graph.call_method("clone", (view,)) for view in made]
        values.update(zip(op["makes"], made))
    results = [torch_argument(result, values) for result in call["results"]]
    graph.output(tuple(results))
    return torch.fx.GraphModule({}, graph).forward


def torch_argument(value, values):
    """An argument of an op as PyTorch takes it.

    Args:
        value: The argument as ``Arg`` (``program.rs``) hands it over.
        values: What stands for each value, by its number.
    """
    if isinstance(value, list):
        return [torch_argument(v, values) for v in value]
    if not isinstance(value, tuple):
        return value
    kind, what = value
    if kind == "value":
        return values[what]
    if kind == "device":
        return torch.device(what)
    return getattr(torch, what)
