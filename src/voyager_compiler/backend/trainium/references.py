"""``tensors.pt``, the references a compiled Trainium program's kernels are
checked against (``runtime/check.py``): every HBM tensor its manifest names,
as running the bufferized graph computes it (``record``).
"""

import torch

from voyager_compiler.shape_prop import fetch_attr


def record(gm, args, manifest, path, steps=True):
    """Save to ``path`` the value of every HBM box ``manifest`` names, as
    running the bufferized ``gm`` on the flat ``args`` computes it: the
    inputs and parameters as they come in, a box a kernel reads as the
    first such kernel starts -- finished, and not yet reused by the memory
    plan -- a box a kernel stores into under its result's name as that
    kernel leaves it, and the rest as the run leaves them.  These are the
    references the kernels are checked against; without ``steps`` only the
    inputs and parameters are kept, what a trace needs, and nothing is
    run."""
    given = set(manifest["inputs"]) | set(manifest["params"])
    if not steps:
        placeholders = [n for n in gm.graph.nodes if n.op == "placeholder"]
        values = {n.name: a for n, a in zip(placeholders, args)}
        values.update(
            (n.name, fetch_attr(gm, n.target))
            for n in gm.graph.nodes
            if n.op == "get_attr"
        )
        torch.save({k: v for k, v in values.items() if k in given}, path)
        return
    scalars = set(manifest["scalars"])
    before, after = {}, {}
    for step in manifest["steps"]:
        # The kernels' inputs alone: a host statement before a kernel may
        # read a tensor (a view of it) the host writes after it.
        if step["kernel"] is not None:
            before.setdefault(step["ops"][0], []).extend(step["inputs"])
        # A tensor a kernel stores into, under its result's name, as the
        # kernel leaves it.
        after.setdefault(step["ops"][1], []).extend(
            step.get("written", {}).items()
        )
    nodes = {n.name: n for n in gm.graph.nodes}
    values = {}

    def keep(name, value):
        if name not in values and isinstance(value, torch.Tensor):
            values[name] = value.detach().clone()

    class Recorder(torch.fx.Interpreter):
        def run_node(self, node):
            for name in before.get(node.name, ()):
                if nodes.get(name) in self.env:
                    keep(name, self.env[nodes[name]])
            value = super().run_node(node)
            for result, name in after.get(node.name, ()):
                keep(result, self.env[nodes[name]])
            if node.name in given:
                keep(node.name, value)
            if node.name in scalars:
                keep(node.name, torch.tensor(value))
            return value

    recorder = Recorder(gm, garbage_collect_values=False)
    recorder.run(*args)
    # What no step reads -- the model's outputs -- as the run leaves it.
    for step in manifest["steps"]:
        for name in step["outputs"]:
            if nodes.get(name) in recorder.env:
                keep(name, recorder.env[nodes[name]])
    torch.save(values, path)
