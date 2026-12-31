"""A compiled module, to be run in place of the graph it came from."""

import operator

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

from voyager_compiler import _native
from voyager_compiler.shape_prop import fetch_attr, written_buffers

from . import interpret, interpret_kernel

# The ``GraphModule.meta`` key of a compiled graph with its ``Compiled``.
COMPILED = "compiled"
# The spaces of the buffers that a dump has as the program leaves them.
KEPT = ("dram", "immediate")


def _as_buffer(value, is_wide=False):
    """A tensor as a program has it: in the memory of the CPU, dense by rows,
    and a float in float64 if ``is_wide``; a copy if it is not.  A number
    stays one."""
    if not isinstance(value, torch.Tensor):
        return value
    if is_wide and value.is_floating_point():
        value = value.double()
    return value.cpu().contiguous()


def _write_back(buffer, tensor):
    """Gives ``tensor`` what the program left in ``buffer``."""
    if buffer is tensor:
        return
    # An expanded tensor cannot be written in place, by the program neither.
    if all(n < 2 or step for n, step in zip(tensor.shape, tensor.stride())):
        tensor.copy_(buffer)


class Compiled:
    """Runs a compiled program, whole or one kernel of it.

    Args:
        module: The program.
        dtypes: The dtypes PyTorch holds its values in.
        places: The names of all places in the program that hold a value of
            the graph.
        model: The graph, which stores the parameters.
    """

    def __init__(self, module, dtypes, places, model):
        self._module = module
        self._dtypes = dtypes
        self._places = places
        self._model = model

    def run(self, inputs, seen=None, is_wide=False):
        """What the program computes.

        Args:
            inputs: Its tensors, in the order it takes them.  A buffer it
                writes is written in place.
            seen: Called behind each operation, if given (``interpret``).
            is_wide: Whether to compute in float64 (``interpret``).

        Returns:
            The results as a flat list.
        """
        held = [_as_buffer(value, is_wide) for value in inputs]
        moved = {}

        def parameter(path):
            tensor = fetch_attr(self._model, path)
            buffer = _as_buffer(tensor, is_wide)
            if buffer is not tensor:
                return moved.setdefault(path, buffer)
            return tensor

        results = interpret(
            self._module, held, parameter, self._dtypes, seen, is_wide
        )
        for tensor, buffer in zip(inputs, held):
            _write_back(buffer, tensor)
        for path, buffer in moved.items():
            _write_back(buffer, fetch_attr(self._model, path))
        return results

    def run_kernel(self, kernel, given, wanted, tables):
        """What one kernel computes when it runs alone.

        Args:
            kernel: Its name.
            given: By place, the values that it reads, which it may write
                into.
            wanted: The places whose values are asked for.
            tables: By place, where the blocks of each sparse matrix start
                that a kernel before it stored; that of its own is added.

        Returns:
            ``(results, table)``: the values that are asked for, and the block
            table of the sparse matrix that it stores, or None.
        """
        reads, writes = _native.block_tables(self._module, kernel, self._places)
        buffers = {place: _as_buffer(value) for place, value in given.items()}
        buffers.update((table, tables[table]) for table in reads)
        results = interpret_kernel(
            self._module,
            kernel,
            buffers,
            [*wanted, *writes],
            lambda path: _as_buffer(fetch_attr(self._model, path)),
            self._dtypes,
        )
        made = results[len(wanted) :]
        tables.update(zip(writes, made))
        return results[: len(wanted)], made[0] if made else None

    def dump_tensors(self, inputs, directory):
        """Runs the program and writes its tensors to ``directory``, as float32
        in ``<name>.bin``: the inputs, the parameters, the buffers in DRAM and
        the numbers that the CPU keeps as the program leaves them, and on the
        first step it runs on what each op makes and what each dispatch leaves
        in its tiles.  The inputs and the buffers of the graph stay as they
        are."""
        directory.mkdir(exist_ok=True)
        before = [
            (buffer, buffer.clone())
            for path in written_buffers(self._model.graph)
            if isinstance(buffer := fetch_attr(self._model, path), torch.Tensor)
        ]
        # The tiles by where they begin.
        buffers, tiles, saved = {}, {}, set()

        def save(name, value):
            name = name.replace("#", "__")
            if isinstance(value, torch.Tensor) and name not in saved:
                saved.add(name)
                value = value.detach().contiguous().float().numpy()
                value.tofile(directory / f"{name}.bin")

        def seen(name, op, arguments, results):
            if op == "get_attr" and "qmap" in name:
                return  # The table of a dtype's codes, no tensor of the model.
            if op == "get_attr" or arguments.get("space") in KEPT:
                buffers[name] = results[0]
            elif op == "voyager.alloc":
                tiles[results[0].data_ptr()] = name
            elif op == "voyager.dispatch":
                for out in arguments["outs"]:
                    if out.data_ptr() in tiles:
                        save(tiles[out.data_ptr()], out)
            elif op.startswith(("aten.", "quantized_ops.")):
                names = [name]
                if len(results) > 1:
                    names = [f"{name}#{i}" for i in range(len(results))]
                for name, result in zip(names, results):
                    save(name, result)

        inputs = [v.clone() if torch.is_tensor(v) else v for v in inputs]
        nodes = self._model.graph.find_nodes(op="placeholder")
        buffers.update(zip([node.name for node in nodes], inputs))
        self.run(inputs, seen=seen)
        for name, value in buffers.items():
            save(name, value)
        for buffer, value in before:
            buffer.copy_(value)

    def as_module(self):
        """A module that takes and gives what the graph does and runs the
        program."""
        graph = torch.fx.Graph()
        inputs = [
            graph.create_node("placeholder", node.target, node.args)
            for node in self._model.graph.find_nodes(op="placeholder")
        ]
        results = graph.call_function(self.run, (inputs,))
        (outputs,) = self._model.graph.output_node().args
        outputs, spec = tree_flatten(outputs)
        outputs = [
            graph.call_function(operator.getitem, (results, i))
            for i in range(len(outputs))
        ]
        graph.output(tree_unflatten(outputs, spec))
        graph.set_codegen(self._model.graph._codegen)
        return torch.fx.GraphModule({}, graph)
