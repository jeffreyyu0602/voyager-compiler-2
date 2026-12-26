"""A compiled module, to be run in place of the graph it came from."""

import operator

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten

from voyager_compiler import _native
from voyager_compiler.codegen.bufferize.utils import collect_codebook_nodes
from voyager_compiler.shape_prop import fetch_attr, written_buffers

from . import interpret, interpret_kernel


def _as_buffer(value):
    """A tensor as a program has it: in the memory of the CPU, dense by rows; a
    copy if it is not.  A number stays one."""
    if isinstance(value, torch.Tensor):
        return value.cpu().contiguous()
    return value


def _write_back(buffer, tensor):
    """Gives ``tensor`` what the program left in ``buffer``."""
    if buffer is tensor:
        return
    # An expanded tensor cannot be written in place, by the program neither.
    if all(n < 2 or step for n, step in zip(tensor.shape, tensor.stride())):
        tensor.copy_(buffer)


class Compiled:
    """Runs a module with buffers, whole or one kernel of it.

    Args:
        module: The module.
        dtypes: The dtypes PyTorch holds its values in.
        stands: By the name of a value of the module of tensors it was made
            from, the name of what stands for it.
        kernels: Of each kernel its ``name`` in the module, its ``layer``, by
            which it is run, and the names of the values it ``reads``.
        model: The graph, which stores the parameters.
    """

    def __init__(self, module, dtypes, stands, kernels, model):
        self._module = module
        self._dtypes = dtypes
        self._stands = stands
        self._by_layer = {kernel.layer: kernel for kernel in kernels}
        # The buffers that no value of the module of tensors stands for: where
        # the blocks of a sparse matrix start.  Those a kernel reads, and those
        # it writes.
        known = list(stands.values())
        self._tables = {
            kernel.name: _native.block_tables(module, kernel.name, known)
            for kernel in kernels
        }
        self._model = model

    @property
    def kernels(self):
        """The layers of the kernels, by which each can run alone."""
        return set(self._by_layer)

    def _results(self, name):
        """What the results of a kernel lie in, in their order."""
        single = self._stands.get(name)
        if single is not None:
            return [single]
        count = 0
        while f"{name}#{count}" in self._stands:
            count += 1
        return [self._stands[f"{name}#{i}"] for i in range(count)]

    def tables(self, layer):
        """The kernels whose block tables ``layer`` takes behind its
        inputs."""
        reads, _ = self._tables[self._by_layer[layer].name]
        makers = {
            buffer: kernel.layer
            for kernel in self._by_layer.values()
            for buffer in self._tables[kernel.name][1]
        }
        return [makers[buffer] for buffer in reads]

    def run(self, inputs, layer=None, seen=None):
        """What the program computes.

        Args:
            inputs: Its tensors, in the order it takes them.  A buffer it
                writes is written in place.
            layer: The kernel to run alone, on its own inputs; None runs the
                whole program.
            seen: Called behind each operation of the whole program, if given
                (``interpret``).

        Returns:
            The results as a flat list; behind those of one kernel, the block
            table it writes.
        """
        held = [_as_buffer(value) for value in inputs]
        moved = {}

        def parameter(path):
            tensor = fetch_attr(self._model, path)
            buffer = _as_buffer(tensor)
            if buffer is not tensor:
                return moved.setdefault(path, buffer)
            return tensor

        if layer is None:
            results = interpret(
                self._module, held, parameter, self._dtypes, seen
            )
        else:
            results = self._run_kernel(layer, held, parameter)
        for tensor, buffer in zip(inputs, held):
            _write_back(buffer, tensor)
        for path, buffer in moved.items():
            _write_back(buffer, fetch_attr(self._model, path))
        return results

    def _run_kernel(self, layer, inputs, parameter):
        kernel = self._by_layer[layer]
        reads, writes = self._tables[kernel.name]
        operands = [self._stands[name] for name in kernel.reads.values()]
        given = dict(zip([*operands, *reads], inputs, strict=True))
        wanted = [*self._results(kernel.name), *writes]
        return interpret_kernel(
            self._module, kernel.name, given, wanted, parameter, self._dtypes
        )

    def dump_tensors(self, inputs, directory):
        """Runs the program and writes its tensors to ``directory``, as float32
        in ``<name>.bin``: the inputs, the parameters and the buffers in DRAM
        as the program leaves them, and on the first step it runs on what each
        op makes and what each dispatch leaves in its tiles.  The inputs and the
        buffers of the graph stay as they are."""
        directory.mkdir(exist_ok=True)
        before = [
            (buffer, buffer.clone())
            for path in written_buffers(self._model.graph)
            if isinstance(buffer := fetch_attr(self._model, path), torch.Tensor)
        ]
        # The tables of a dtype's codes are no tensors of the model.
        tables = {
            node.name
            for node in collect_codebook_nodes(self._model)
            if "qmap" in node.name
        }
        # The tiles by where they begin.
        buffers, tiles, saved = {}, {}, set()

        def save(name, value):
            name = name.replace("#", "__")
            if isinstance(value, torch.Tensor) and name not in tables | saved:
                saved.add(name)
                value = value.detach().contiguous().float().numpy()
                value.tofile(directory / f"{name}.bin")

        def seen(name, op, arguments, results):
            if op == "get_attr" or arguments.get("space") == "dram":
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
