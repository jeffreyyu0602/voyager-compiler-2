"""A set of graphs exported from one model and quantized together.

``Program`` exports a model's named stages -- each a module over the
model's parameters and buffers with its example inputs (``Stage``) -- and,
for training, the joint graph ``prepare_training`` captures; prepares them,
shares their fake-quants, and calibrates, freezes and converts them
together, so a weight several stages read is quantized once and the state
one stage writes is the tensor the next reads.  It runs one graph as it is;
anything that drives the graphs in a loop is a runner's
(``voyager_compiler.runners``).
"""

import itertools
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    Mapping,
    Optional,
    Sequence,
    Tuple,
)

import torch
from torch import nn
from torch.fx import GraphModule
from torchao.quantization.pt2e import FakeQuantizeBase

from voyager_compiler.export_utils import export_model
from voyager_compiler.ops.layout import (
    DEFAULT_WEIGHT_LAYOUT,
    GEMM_WEIGHT_LAYOUTS,
)
from voyager_compiler.quantization.quantize_pt2e import (
    convert_pt2e,
    freeze_weights,
    prepare_pt2e,
)
from voyager_compiler.quantization.sharing import share_fake_quants
from voyager_compiler.quantization.training import (
    DEFAULT_BACKWARD_OVERRIDE,
    prepare_training,
)
from voyager_compiler.shape_prop import OWNER, fetch_attr, written_buffers

Rewrite = Callable[[GraphModule, str], None]

# The name a calibration call gives the training graphs.
TRAINING = "training"
# The training graphs' names in ``Program.graphs`` (``capture_training``).
TRAINING_GRAPHS = ("joint", "forward", "backward")

# One calibration call: a stage name (or ``TRAINING``), its positional and
# keyword inputs.
Call = Tuple[str, Tuple[Any, ...], Dict[str, Any]]


@dataclass
class Stage:
    """One graph to export: a module and its example inputs.

    Args:
        module: The module exported; its parameters and buffers are the
            model's own, or modules over them.
        args: Positional example inputs.
        kwargs: Keyword example inputs, or None for none.
        dynamic_shapes: Dynamic dimensions of the inputs, keyed by the
            module's parameter names, or None for static shapes.
        exporter: Exports the module, called as ``export_model`` is with
            the module, ``args``, ``kwargs`` and ``dynamic_shapes=``: a
            stage over state a module reaches through plain Python objects,
            such as a Hugging Face cache, needs torchdynamo (``strict``)
            to see it as the module's buffers.
    """

    module: nn.Module
    args: Tuple[Any, ...] = ()
    kwargs: Optional[Dict[str, Any]] = None
    dynamic_shapes: Optional[Dict[str, Any]] = None
    exporter: Callable[..., GraphModule] = export_model


def _quantizer(quantizer, name: str):
    """The quantizer of stage ``name``: one of a mapping by name, else the
    one quantizer given for every stage."""
    return quantizer[name] if isinstance(quantizer, Mapping) else quantizer


def _model_paths(module: nn.Module, model: nn.Module) -> Dict[str, str]:
    """Each module path of ``module`` that names a module of ``model`` ->
    that module's path in ``model``.  A path of a wrapper module of
    ``module``'s own maps to nothing."""
    in_model = {}
    for path, sub in model.named_modules():
        in_model.setdefault(id(sub), path)
    return {
        path: in_model[id(sub)]
        for path, sub in module.named_modules(remove_duplicate=False)
        if id(sub) in in_model
    }


def _holds_buffer(graph: GraphModule, name: str) -> bool:
    """Whether ``graph`` holds a buffer under the full name ``name``."""
    path, _, attr = name.rpartition(".")
    try:
        owner = graph.get_submodule(path)
    except AttributeError:
        return False
    return attr in owner._buffers


def _share_written_buffers(
    graphs: Sequence[GraphModule], model: nn.Module
) -> None:
    """Make every buffer a graph writes one tensor, under its name, in each
    graph holding that name: the first such graph's.

    Two of ``model``'s own buffers stay apart: the model already says they
    are two states, which two stages' modules may hold under one name (a
    chunk's ``writes``, a different state in each chunk).

    Raises:
        ValueError: Two graphs hold a written buffer of one name at
            different shapes or dtypes.
    """
    model_buffers = {id(buffer) for buffer in model.buffers()}
    written = set().union(*(written_buffers(g.graph) for g in graphs))
    for name in sorted(written):
        holders = [g for g in graphs if _holds_buffer(g, name)]
        if len(holders) < 2:
            continue
        kept = fetch_attr(holders[0], name)
        for graph in holders[1:]:
            own = fetch_attr(graph, name)
            if own is kept or (
                id(own) in model_buffers and id(kept) in model_buffers
            ):
                continue
            if own.shape != kept.shape or own.dtype != kept.dtype:
                raise ValueError(
                    f"{name} is {tuple(kept.shape)} {kept.dtype} in one "
                    f"stage and {tuple(own.shape)} {own.dtype} in another"
                )
            path, _, attr = name.rpartition(".")
            owner = graph.get_submodule(path)
            delattr(owner, attr)
            owner.register_buffer(attr, kept, persistent=False)


def _record_owners(graphs: Sequence[GraphModule], model: nn.Module) -> None:
    """Record on every ``get_attr`` of ``graphs`` that reads a parameter or
    buffer of ``model`` that tensor's state-dict name (``meta[OWNER]``):
    the fact the compiler matches the programs' weights by, whatever target
    each graph's export gave the tensor."""
    owners = {}
    for name, tensor in itertools.chain(
        model.named_parameters(remove_duplicate=False),
        model.named_buffers(remove_duplicate=False),
    ):
        # A tensor reached under several names takes its first.
        owners.setdefault(id(tensor), name)
    for graph in graphs:
        for module in graph.modules():
            if not isinstance(module, GraphModule):
                continue
            for node in module.graph.find_nodes(op="get_attr"):
                owner = owners.get(id(fetch_attr(module, node.target)))
                if owner is not None:
                    node.meta[OWNER] = owner


class Program(nn.Module):
    """A model's stages, exported, prepared and quantized together.

    Each stage is exported in eval mode, rewritten and prepared, in the
    order ``stages`` gives; with ``training``, the model is also exported in
    train mode into the joint, forward and backward graphs of
    ``prepare_training``, after which the model's forward runs the training
    graphs.  Every graph reads the
    model's own parameters.  The fake-quants that guard one operand the
    same way in several graphs are one module (``share_fake_quants``), each
    stage's module paths mapped to the model's by module identity, so
    calibrating one graph calibrates the others.  A buffer a stage writes
    is one tensor, under its name, in every stage holding that name, so the
    state one stage writes is what the next reads.

    ``eval()`` fixes every scale and ``train()`` lets them move again.  The
    stages take one of three forms: prepared, as built; frozen
    (``freeze``), each weight's fake-quant computed once; converted
    (``convert``), real quantize and dequantize ops -- the graphs the
    compiler's ``transform`` and ``compile`` take.  The state dict holds the
    model's own tensors and every fake-quant: the training graphs' under
    ``model.training_quantizers`` and each stage's under
    ``inference_quantizers.<stage>``.

    Args:
        model: The module whose parameters and buffers every stage reads.
        quantizer: Annotates every export, or a mapping from a stage name
            (or ``"training"``) to the quantizer of that stage.
        stages: The stages to export, by name, in the order they are
            prepared, which ``transform_programs`` and ``lower`` follow too.
        training: The training stage: ``model`` itself, whose forward
            returns the loss or an output with a ``loss`` attribute, and its
            example inputs; None when no training graphs are built.
        rewrite: Called with each exported stage graph and its name before
            it is prepared, for rewrites that must precede quantization;
            None for none.
        backward_override: As ``prepare_training`` takes.
        weight_layout: How every graph stores the linear weights: ``"kc"``
            [out, in] or ``"ck"`` [in, out]; set on each stage graph as
            ``meta["weight_layout"]``, which ``transform`` reads.

    Raises:
        ValueError: Neither a stage nor a training stage is given, the
            training stage's module is not ``model``, a stage is named like
            a training graph beside one, ``weight_layout`` is neither
            layout, or two stages hold a written buffer of one name at
            different shapes.
    """

    def __init__(
        self,
        model: nn.Module,
        quantizer,
        stages: Mapping[str, Stage],
        *,
        training: Optional[Stage] = None,
        rewrite: Optional[Rewrite] = None,
        backward_override: str = DEFAULT_BACKWARD_OVERRIDE,
        weight_layout: str = DEFAULT_WEIGHT_LAYOUT,
    ) -> None:
        super().__init__()
        if not stages and training is None:
            raise ValueError("a Program needs a stage or a training stage")
        if training is not None and training.module is not model:
            raise ValueError("the training stage's module must be the model")
        if training is not None and set(stages) & set(TRAINING_GRAPHS):
            raise ValueError(
                f"with a training stage, no stage may be named one of "
                f"{TRAINING_GRAPHS}"
            )
        if weight_layout not in GEMM_WEIGHT_LAYOUTS:
            raise ValueError(
                f"weight_layout {weight_layout!r} is not one of "
                f"{GEMM_WEIGHT_LAYOUTS}"
            )
        self.model = model
        self.stages = dict(stages)
        self.training_stage = training
        self.weight_layout = weight_layout
        self.converted = False
        graphs = {}
        for name, stage in self.stages.items():
            graph = stage.exporter(
                stage.module.eval(),
                stage.args,
                stage.kwargs,
                dynamic_shapes=stage.dynamic_shapes,
            )
            if rewrite is not None:
                rewrite(graph, name)
            graph = prepare_pt2e(graph, _quantizer(quantizer, name))
            graph.meta["weight_layout"] = weight_layout
            graphs[name] = graph
        _share_written_buffers(list(graphs.values()), model)
        _record_owners(list(graphs.values()), model)
        self.graphs = dict(graphs)
        shared = list(graphs.values())
        paths = [_model_paths(s.module, model) for s in self.stages.values()]
        holders, roots = {}, {}
        if training is not None:
            prepare_training(
                model.train(),
                _quantizer(quantizer, TRAINING),
                training.args,
                training.kwargs,
                training.dynamic_shapes,
                backward_override=backward_override,
            )
            self.graphs.update(model.forward.graphs)
            joint = self.graphs["joint"]
            shared.append(joint)
            paths.append(_model_paths(model, model))
            holders[joint] = [
                self.graphs["forward"],
                self.graphs["backward"],
                self.training_quantizers,
            ]
            roots[joint] = model
        self.reports = share_fake_quants(shared, paths, holders, roots)
        self.inference_quantizers = nn.ModuleDict(
            {
                name: nn.ModuleDict(
                    {
                        attr: module
                        for attr, module in graph.named_children()
                        if isinstance(module, FakeQuantizeBase)
                    }
                )
                for name, graph in graphs.items()
            }
        )
        nn.Module.train(self, False)

    @property
    def device(self) -> torch.device:
        """Where the model and its graphs live."""
        return next(self.model.parameters()).device

    @property
    def training_quantizers(self) -> nn.Module:
        """The training graphs' fake-quants, as ``prepare_training`` holds
        them."""
        return self.model.training_quantizers

    def fake_quants(self) -> Iterator[FakeQuantizeBase]:
        """Yield every fake-quant of the graphs, a shared one once, and those
        ``inference_quantizers`` holds beyond them: a frozen graph's reads of
        its caches run outside it."""
        seen = set()
        holders = [*self.graphs.values(), self.inference_quantizers]
        for holder in holders:
            for module in holder.modules():
                if (
                    isinstance(module, FakeQuantizeBase)
                    and id(module) not in seen
                ):
                    seen.add(id(module))
                    yield module

    def enable_observers(self) -> None:
        """Let every scale follow the values it sees."""
        for fake_quant in self.fake_quants():
            fake_quant.enable_observer()

    def disable_observers(self) -> None:
        """Fix every scale except the gradients', which keep moving."""
        for fake_quant in self.fake_quants():
            fake_quant.disable_observer()
        if self.training_stage is None:
            return
        for name in self.training_quantizers.gradients:
            getattr(self.training_quantizers, name).enable_observer()

    def train(self, mode: bool = True) -> "Program":
        """Switch modes as ``nn.Module.train`` does, with the observers on
        in train mode and off in eval mode.

        Raises:
            RuntimeError: Train mode was asked of a converted program.
        """
        if mode and self.converted:
            raise RuntimeError("A converted program has its weights baked")
        nn.Module.train(self, mode)
        if mode:
            self.enable_observers()
        else:
            self.disable_observers()
        return self

    def forward(self, *args, **kwargs):
        """Run the captured training forward.

        Raises:
            RuntimeError: The program was converted, or built without its
                training graphs.
        """
        if self.converted:
            raise RuntimeError("A converted program has its weights baked")
        if self.training_stage is None:
            raise RuntimeError("The program was built without training graphs")
        return self.model(*args, **kwargs)

    def run(self, name: str, *args, **kwargs):
        """Run stage ``name``'s graph as it is."""
        return self.graphs[name](*args, **kwargs)

    def state(self, *names: str) -> Dict[str, torch.Tensor]:
        """The buffers stages ``names`` -- every stage when none is named --
        write in place, each once: a KV cache, a recurrent state, what one
        stage hands the next.  Each is named by the state-dict name of the
        model tensor it is (``meta[OWNER]``), else by its target; a second
        tensor under a name already taken -- two stages' states the model
        does not own, held under one target -- is named
        ``<stage>.<target>``.  A region's branch, which ``written_buffers``
        names beside the operands it may write, is no buffer."""
        state = {}
        for name in names or self.stages:
            graph = self.graphs[name]
            owners = {
                node.target: node.meta[OWNER]
                for node in graph.graph.find_nodes(op="get_attr")
                if OWNER in node.meta
            }
            for target in sorted(written_buffers(graph.graph)):
                value = fetch_attr(graph, target)
                if not isinstance(value, torch.Tensor):
                    continue
                key = owners.get(target, target)
                if key in state and state[key] is not value:
                    key = f"{name}.{target}"
                state.setdefault(key, value)
        return state

    def calibrate(self, rounds: Sequence[Sequence[Call]]) -> None:
        """Run the calibration ``rounds`` with every observer on.

        Each round is a sequence of calls: a stage name, or ``"training"``
        for a forward and backward of the training graphs in train mode,
        with its positional and keyword inputs.  The rounds run once each,
        in order: a delayed-scaling scale comes from the calls before the
        one it quantizes, so it takes at least two.  The gradients the
        training calls leave are dropped; ``eval()`` then fixes the scales.
        A program with no fake-quant has nothing to calibrate.
        """
        if next(self.fake_quants(), None) is None:
            return
        self.enable_observers()
        for calls in rounds:
            for name, args, kwargs in calls:
                self._calibrate_call(name, args, kwargs)
        if self.training_stage is not None:
            self.model.zero_grad(set_to_none=True)

    def _calibrate_call(self, name: str, args, kwargs) -> None:
        """Run one calibration call (see ``calibrate``)."""
        if name != TRAINING:
            self.run(name, *args, **kwargs)
            return
        if not self.training:
            self.train()
        with torch.enable_grad():
            output = self(*args, **kwargs)
            loss = output if isinstance(output, torch.Tensor) else output.loss
            loss.backward()

    def freeze(self) -> None:
        """Bake each weight's fake-quantization into the stage graphs
        (``freeze_weights``), for evaluation with the scales fixed.  A
        weight every stage quantizes alike is written in place, so the
        training graphs read it quantized and their fake-quant of it is
        switched off; ``convert`` rejects the frozen graphs.

        Raises:
            RuntimeError: The program was built without stages.
            ValueError: The program is frozen already.
        """
        graphs = {name: self.graphs[name] for name in self.stages}
        if not graphs:
            raise RuntimeError("The program was built without stages")
        if any(graph.meta.get("frozen_weights") for graph in graphs.values()):
            raise ValueError("The program is frozen already")
        for module in freeze_weights(*graphs.values()):
            module.disable_fake_quant()
        for name, graph in graphs.items():
            kept = {id(m) for m in graph.modules()}
            quantizers = self.inference_quantizers[name]
            for attr in [a for a, m in quantizers.items() if id(m) not in kept]:
                del quantizers[attr]

    def convert(
        self,
        output_dtype: Optional[str] = None,
        mismatched_weights: str = "copy",
    ) -> None:
        """Bake the stage graphs (``convert_pt2e``) and drop their
        fake-quants.  The weights they share with the training graphs are
        quantized in place, so ``forward`` and ``train`` raise from here on.

        Args:
            output_dtype: As ``convert_pt2e``'s ``accumulation_dtype``.
            mismatched_weights: As ``convert_pt2e`` takes.

        Raises:
            RuntimeError: The program was built without stages.
        """
        graphs = [self.graphs[name] for name in self.stages]
        if not graphs:
            raise RuntimeError("The program was built without stages")
        convert_pt2e(
            graphs,
            output_dtype,
            mismatched_weights=mismatched_weights,
        )
        self.inference_quantizers.clear()
        self.converted = True
