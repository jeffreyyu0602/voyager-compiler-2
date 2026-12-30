"""A model's stages, exported, quantized, lowered and compiled together.

``Program`` exports a model's named stages -- each a module over the
model's parameters and buffers with its example inputs (``Stage``) -- and,
for training, the joint graph ``prepare_training`` captures; prepares them,
shares their fake-quants, and calibrates, freezes and converts them
together, so a weight several stages read is quantized once and the state
one stage writes is the tensor the next reads.  ``transform`` lowers the
converted stages and ``compile`` compiles them as one connected program:
the stages run one after another on one accelerator, a tensor several hold
is stored once, in one form and under one name, at one DRAM address, and
the program holds that record (``stored``).  ``run`` runs a stage in the
form it is in, a lowered stage at any input shape its export allows;
anything that drives the stages in a loop is a runner's
(``voyager_compiler.runners``).
"""

import copy
import functools
import inspect
import itertools
import logging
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
    Union,
)

import torch
from torch import nn
from torch.fx import GraphModule
from torch.fx.experimental.symbolic_shapes import statically_known_true
from torch.utils._pytree import tree_flatten
from torchao.quantization.pt2e import FakeQuantizeBase

from voyager_compiler.codegen import (
    decide_stored_layouts,
    quantize_attention_backwards,
    extract_input_preprocessor,
    format_buffers,
    reorder_stepped_reads,
    replace_unrun_convs,
)
from voyager_compiler.codegen.shared_weights import (
    StoredWeights,
    share_weights,
)
from voyager_compiler.export_utils import export_model, rewrite_gemms
from voyager_compiler.hardware_config import float_accumulator
from voyager_compiler.pipeline import (
    compile,
    finish_transform,
    install_constants,
    transform,
)
from voyager_compiler.quantization.quantize_pt2e import (
    convert_pt2e,
    freeze_weights,
    prepare_pt2e,
    type_gemm_results,
)
from voyager_compiler.quantization.sharing import share_fake_quants
from voyager_compiler.quantization.training import (
    DEFAULT_BACKWARD_OVERRIDE,
    TRAINING,
    TRAINING_GRAPHS,
    gradient_program,
    prepare_training,
    update_program,
)
from voyager_compiler.shape_prop import (
    FUNCTIONAL_WRITES,
    OWNER,
    STATE_BUFFERS,
    STATE_LAYOUTS,
    ShapeProp,
    buffers_written_by,
    chooses_cache_format,
    fake_like,
    fetch_attr,
    read_buffers,
    share_state,
    written_buffers,
)

logger = logging.getLogger(__name__)

Rewrite = Callable[[GraphModule, str], None]

# A training step's stages, in the order they run (``Program.convert``).
GRADIENT, UPDATE = "gradient", "update"

# One calibration call: a stage name (or ``TRAINING``), its positional and
# keyword inputs.
Call = Tuple[str, Tuple[Any, ...], Dict[str, Any]]
# The inputs a lowered graph takes: positional and keyword.
Inputs = Tuple[Tuple[Any, ...], Dict[str, Any]]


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
        host_preprocessing: The host runs the ops the stage's first input
            goes through before its first computation (a quantize, a
            permute, an im2col): ``Program.transform`` moves them out of
            the lowered graph into a preprocessor of their own
            (``Program.preprocess``), and the lowered graph takes their
            result.  False keeps them in the lowered graph.
    """

    module: nn.Module
    args: Tuple[Any, ...] = ()
    kwargs: Optional[Dict[str, Any]] = None
    dynamic_shapes: Optional[Dict[str, Any]] = None
    exporter: Callable[..., GraphModule] = export_model
    host_preprocessing: bool = False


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


def _training_inputs(graphs, model, batch, optimizer):
    """The inputs of a training step's stages, one tensor per input name
    across them, so an input both read -- a parameter, its gradient, the
    optimizer's state -- is one tensor: the model's own parameters and
    buffers, ``batch`` for the gradient stage's other inputs, in order,
    each group's learning rate as ``optimizer`` holds it, and zeros for the
    gradients and the optimizer's state as before a first step.

    Returns:
        Each stage's flat inputs, by name.
    """
    tensors = {
        name.replace(".", "_"): tensor
        for name, tensor in [*model.named_parameters(), *model.named_buffers()]
    }
    batch = iter(batch)
    inputs = {}
    for kind, graph in graphs.items():
        values = []
        for node in graph.graph.find_nodes(op="placeholder"):
            if node.name not in tensors:
                val = node.meta["val"]
                if node.name.startswith("lr_"):
                    group = int(node.name.removeprefix("lr_"))
                    lr = optimizer.param_groups[group]["lr"]
                    tensors[node.name] = torch.as_tensor(lr)
                elif kind == GRADIENT and not node.name.endswith("_grad"):
                    tensors[node.name] = next(batch)
                else:
                    tensors[node.name] = torch.zeros(val.shape, dtype=val.dtype)
            values.append(tensors[node.name])
        inputs[kind] = values
    return inputs


def _copy_graph(graph: GraphModule) -> GraphModule:
    """A copy of ``graph`` to lower on its own: its nodes copied, its
    weights and state the very tensors ``graph`` holds."""
    copied = GraphModule(graph, copy.deepcopy(graph.graph))
    copied.meta.update(graph.meta)
    return copied


@dataclass
class StoredState:
    """How the program stores one state buffer, as the first stage to store
    it stores it.

    Attributes:
        formats: The cache formats of a KV cache stored quantized
            (``meta["cache_formats"]``); None for one stored as it is.
        layout: The order its dims are stored in, a permutation of its
            logical dims (``meta[STATE_LAYOUTS]``); None for the logical
            order, the only one a backend's ``transform`` keeps unless it
            stores the buffer otherwise.
        source: The model's own tensor, which the stages held before
            ``transform``; None for a buffer a transform added.
        held: The one tensor every lowered stage holds the buffer in: the
            model's own, or the copy the first stage to store it in
            ``layout`` made.
    """

    formats: Optional[list] = None
    layout: Optional[Tuple[int, ...]] = None
    source: Optional[torch.Tensor] = None
    held: Optional[torch.Tensor] = None


def _formats_written(graph: GraphModule, stored: Mapping) -> Optional[dict]:
    """The cache formats, of the ``StoredState`` records ``stored`` by name in
    ``graph``, of the buffers that it writes; None for none."""
    written = written_buffers(graph.graph)
    own = {
        name: record.formats
        for name, record in stored.items()
        if name in written and record.formats is not None
    }
    return own or None


def _held_now(graph: GraphModule, target: str) -> Optional[torch.Tensor]:
    """The tensor ``graph`` holds under ``target`` after ``transform``;
    None when the transform removed the attribute or holds no tensor
    there: such a graph no longer reads the state."""
    try:
        value = fetch_attr(graph, target)
    except RuntimeError:
        # ``fetch_attr``'s error for a target no attribute names.
        return None
    return value if isinstance(value, torch.Tensor) else None


def _shapes(args, kwargs) -> Tuple[Tuple[int, ...], ...]:
    """The shape of each tensor of ``args`` and ``kwargs``, in flat
    order: what picks the lowered graph that takes them."""
    flat, _ = tree_flatten((args, kwargs or {}))
    return tuple(tuple(x.shape) for x in flat if isinstance(x, torch.Tensor))


def _check_exported_range(name: str, stage: Stage, args, kwargs) -> None:
    """Check that stage ``name``'s export takes inputs of the shapes of
    ``args`` and ``kwargs``: each dimension ``stage.dynamic_shapes`` leaves
    static at its example's size, each dynamic one a size its ``Dim``
    takes.

    Raises:
        ValueError: An input of another rank than the example's, or a
            dimension of a size the export does not take, naming the
            stage, the input and the dimension.
    """
    signature = inspect.signature(stage.module.forward)
    given = signature.bind(*args, **(kwargs or {})).arguments
    example = signature.bind(*stage.args, **(stage.kwargs or {})).arguments
    spec = stage.dynamic_shapes or {}
    for param, value in given.items():
        if not isinstance(value, torch.Tensor):
            continue
        reference = example[param]
        if value.dim() != reference.dim():
            raise ValueError(
                f"stage {name}: input {param} has {value.dim()} dims, its "
                f"example {reference.dim()}"
            )
        dims = spec.get(param) or {}
        for dim, (size, exported) in enumerate(
            zip(value.shape, reference.shape)
        ):
            dynamic = dims.get(dim)
            if dynamic is None and size != exported:
                raise ValueError(
                    f"stage {name}: dimension {dim} of input {param} is "
                    f"{size}; the stage was exported static at {exported}"
                )
            if dynamic is not None and not _takes_size(dynamic, size):
                raise ValueError(
                    f"stage {name}: dimension {dim} of input {param} is "
                    f"{size}, outside its export's range "
                    f"[{dynamic.min}, {dynamic.max}]"
                )


def _takes_size(dim, size: int) -> bool:
    """Whether export dimension ``dim`` -- a ``torch.export.Dim``, or one
    derived from another (``root``, ``fn``) -- takes ``size``."""
    root = getattr(dim, "root", None)
    if root is None:
        return dim.min <= size <= dim.max
    return any(dim.fn(value) == size for value in range(root.min, root.max + 1))


class Program(nn.Module):
    """A model's stages, exported, prepared, quantized, lowered and compiled
    together.

    Each stage is exported in eval mode, rewritten and prepared, in the
    order ``stages`` gives; with ``training``, the model is also exported in
    train mode into the joint, forward and backward graphs of
    ``prepare_training``, after which the model's forward runs the training
    graphs.  Every graph reads the model's own parameters.  The fake-quants
    that guard one operand the same way in several graphs are one module
    (``share_fake_quants``), each stage's module paths mapped to the
    model's by module identity, so calibrating one graph calibrates the
    others.  A buffer a stage writes is one tensor, under its name, in every
    stage holding that name, so the state one stage writes is what the next
    reads.

    ``eval()`` fixes every scale and ``train()`` lets them move again.  The
    stages take one of four forms: prepared, as built; frozen (``freeze``),
    each weight's fake-quant computed once; converted (``convert``), real
    quantize and dequantize ops; lowered (``transform``), for the hardware
    ``compile`` compiles them for.  The state dict holds the model's own
    tensors and every fake-quant: the training graphs' under
    ``model.training_quantizers`` and each stage's under
    ``inference_quantizers.<stage>``.

    Args:
        model: The module whose parameters and buffers every stage reads.
        quantizer: Annotates every export, or a mapping from a stage name
            (or ``"training"``) to the quantizer of that stage; None leaves
            every stage unquantized, as exported.
        stages: The stages to export, by name, in the order they run, which
            the program prepares, lowers and compiles them in.
        training: The training stage: ``model`` itself, whose forward
            returns the loss or an output with a ``loss`` attribute, and its
            example inputs; None when no training graphs are built.
        rewrite: Called with each exported stage graph and its name before
            it is prepared, for rewrites that must precede quantization;
            None for none.
        config: The hardware the stages are converted, lowered and compiled
            for (an ``AcceleratorConfig`` or a ``TrainiumConfig``): its
            accumulation dtype types the GEMM results ``convert`` gives,
            and ``transform`` and ``compile`` lower and compile for it.
            None models no hardware: no GEMM is typed, ``transform`` lowers
            with no padding to an array and no unit's rewrites, and
            ``compile`` compiles for no units.
        model_dtype: The model's dtype, which a float32 accumulation types
            the matrix-unit GEMMs by (``type_gemm_results``) and narrowing
            the float32 casts types them by (``transform``'s
            ``keep_fp32``).  None takes ``config``'s vector unit dtype;
            with no ``config`` no GEMM is typed.
        backward_override: As ``prepare_training`` takes.

    Attributes:
        stored: After ``transform``, the record of the tensors the lowered
            stages hold (``StoredWeights``): one tensor, one form and one
            name each, which a stage lowered later adopts and ``compile``
            reads; None before.

    Raises:
        ValueError: Neither a stage nor a training stage is given, the
            training stage's module is not ``model``, a stage is named like
            a training graph or a training step's stage beside one, or two
            stages hold a written buffer of one name at different shapes.
    """

    def __init__(
        self,
        model: nn.Module,
        quantizer,
        stages: Mapping[str, Stage],
        *,
        training: Optional[Stage] = None,
        rewrite: Optional[Rewrite] = None,
        config=None,
        model_dtype: Optional[torch.dtype] = None,
        backward_override: str = DEFAULT_BACKWARD_OVERRIDE,
    ) -> None:
        super().__init__()
        if not stages and training is None:
            raise ValueError("a Program needs a stage or a training stage")
        if training is not None and training.module is not model:
            raise ValueError("the training stage's module must be the model")
        reserved = (*TRAINING_GRAPHS, GRADIENT, UPDATE)
        if training is not None and set(stages) & set(reserved):
            raise ValueError(
                f"with a training stage, no stage may be named one of "
                f"{reserved}"
            )
        self.model = model
        self.config = config
        if model_dtype is None and config is not None:
            model_dtype = config.vector_unit_dtype
        self.model_dtype = model_dtype
        self.stages = dict(stages)
        self.training_stage = training
        self.quantized = quantizer is not None
        self.converted = False
        self.transformed = False
        self.stored = None
        # What ``transform`` was given: its options, and each stage's own.
        self._options = {}
        self._stage_options = {}
        # Each dynamic stage's converted graph, kept to lower it later at
        # another input shape.
        self._exported = {}
        # Each lowered stage's graphs by input shapes (``_shapes``), the
        # example's first.
        self._lowered = {}
        # The inputs each stage's lowered graph is compiled for: its
        # example's, preprocessed when the host preprocesses them.
        self._examples = {}
        # The input preprocessor of each stage the host preprocesses for.
        self._preprocessors = {}
        # The ``StoredState`` of each state buffer: its cache formats and
        # layout as the first stage to store it stores them.  By the model's
        # own tensor, as stages can name one state differently; by name for a
        # buffer that a transform added.
        self._formats = {}
        # The lowered graphs whose deferred constants are installed.
        self._installed = set()
        # The compiled graphs, each with its flat inputs, in compile order.
        self._planned = []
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
            self._replace_unrun_convs(graph)
            if quantizer is not None:
                graph = prepare_pt2e(graph, _quantizer(quantizer, name))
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
                rewrite=self._replace_unrun_convs,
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

    def _replace_unrun_convs(self, graph: GraphModule) -> None:
        """Have an exported ``graph`` hold a GEMM for each conv that the target
        does not run (``Backend.runs_conv``), which the quantizer then sees."""
        if self.config is None or self.config.pe_array_size is None:
            return
        backend = self.config.backend()
        rewrite_gemms(graph, backend.pads_images)
        replace_unrun_convs(graph, backend.runs_conv)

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
        """Run stage ``name`` on ``args`` and ``kwargs`` in the form it is
        in (``graph_to_run``)."""
        graph, args = self.graph_to_run(name, args, kwargs)
        return graph(*args, **kwargs)

    def graph_to_run(self, name: str, args, kwargs):
        """The graph that runs stage ``name`` on ``args`` and ``kwargs`` in
        the form it is in, and the ``args`` that it takes.  A lowered stage
        runs the graph lowered for the inputs' shapes, lowered now the first
        time a shape comes (``transform``'s settings, the decisions the
        program holds), with its deferred constants installed; the host
        preprocesses its input first when the stage asks it to
        (``preprocess``).

        Raises:
            TypeError: The stage has no input of a name in ``kwargs``.
            ValueError: A lowered stage's export does not take the inputs'
                shapes.
        """
        taken = self.stages[name].kwargs or {}
        unknown = [given for given in kwargs if given not in taken]
        if unknown:
            raise TypeError(
                f"stage {name} takes {', '.join(taken) or 'no keywords'}, "
                f"not {', '.join(unknown)}"
            )
        if name not in self._lowered:
            return self.graphs[name], args
        if name in self._preprocessors:
            args = (self._preprocessors[name](args[0]), *args[1:])
        graph = self._lowered_graph(name, args, kwargs)
        if graph not in self._installed:
            install_constants(graph)
            self._installed.add(graph)
        return graph, args

    def example_inputs(self, name: str) -> Inputs:
        """The inputs, ``(args, kwargs)``, stage ``name``'s graph takes at
        its example: the stage's own, preprocessed once the lowered graph
        takes them so (``Stage.host_preprocessing``)."""
        if name in self._examples:
            return self._examples[name]
        stage = self.stages[name]
        return stage.args, stage.kwargs or {}

    def preprocess(self, name: str, *args):
        """The input stage ``name``'s host preprocessing makes of ``args``,
        what its lowered graph takes.

        Raises:
            ValueError: The host preprocesses no input of the stage.
        """
        if name not in self._preprocessors:
            raise ValueError(f"the host preprocesses no input of {name}")
        return self._preprocessors[name](*args)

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
        mismatched_weights: str = "copy",
        optimizer: Union[type, torch.optim.Optimizer, None] = None,
    ) -> None:
        """Bake the stage graphs (``convert_pt2e``), drop their fake-quants
        and type each matrix-unit GEMM's result as the matrix unit of
        ``config`` outputs it (``type_gemm_results``).  The weights they
        share with the training graphs are quantized in place, so
        ``forward`` and ``train`` raise from here on.  With a training stage
        and an ``optimizer``, the program first builds one step of training
        as two stages, ``"gradient"`` -- forward, loss and backward
        (``gradient_program``) -- and ``"update"``, ``optimizer``'s update
        (``update_program``), over one set of inputs: the model's own
        parameters and buffers, the training stage's example batch, each
        group's learning rate, and zeros for the gradients and the
        optimizer's state, as before a first step.

        Args:
            mismatched_weights: As ``convert_pt2e`` takes.
            optimizer: The training step's optimizer: an optimizer of the
                model's parameters, or an optimizer class, built over the
                parameters the loss reaches with its defaults; None builds
                no training step.

        Raises:
            RuntimeError: The program has neither stages nor a training
                step to build.
        """
        names = list(self.stages)
        builds_step = self.training_stage is not None and optimizer is not None
        if not names and not builds_step:
            raise RuntimeError("The program was built without stages")
        output_dtype = (
            None if self.config is None else self.config.matrix_output_dtype()
        )
        accumulation = float_accumulator(output_dtype)
        if builds_step:
            self._build_training_step(optimizer, accumulation)
        if self.quantized and names:
            convert_pt2e(
                [self.graphs[name] for name in names],
                output_dtype,
                mismatched_weights=mismatched_weights,
            )
        for name in names:
            stage = self.stages[name]
            inputs, _ = tree_flatten((stage.args, stage.kwargs or {}))
            type_gemm_results(
                self.graphs[name], accumulation, self.model_dtype, inputs
            )
        self.inference_quantizers.clear()
        self.converted = True

    def _build_training_step(self, optimizer, accumulation):
        """Build the ``"gradient"`` and ``"update"`` stages (``convert``),
        their GEMM results typed as ``convert`` types them."""
        model = self.model
        rewrite = None
        has_hardware = self.config is not None and self.config.pe_array_size
        if has_hardware and self.config.backend().has_attention_backward:
            quantizers = getattr(model, "training_quantizers", None)
            rewrite = functools.partial(
                quantize_attention_backwards,
                error_spec=getattr(quantizers, "error_spec", None),
            )
        gradient = gradient_program(model, rewrite=rewrite)
        if isinstance(optimizer, type):
            # A torch optimizer skips a parameter the loss never reaches,
            # such as a vision tower under a text-only batch: it steps the
            # ones with gradients.
            grads = {
                n.name for n in gradient.graph.find_nodes(op="placeholder")
            }
            optimizer = optimizer(
                p
                for name, p in model.named_parameters()
                if name.replace(".", "_") + "_grad" in grads
            )
        graphs = {GRADIENT: gradient, UPDATE: update_program(model, optimizer)}
        for graph in graphs.values():
            type_gemm_results(graph, accumulation, self.model_dtype)
        stage = self.training_stage
        batch, _ = tree_flatten((stage.args, stage.kwargs))
        inputs = _training_inputs(graphs, model, batch, optimizer)
        for name, graph in graphs.items():
            self.graphs[name] = graph
            self.stages[name] = Stage(graph, tuple(inputs[name]))

    def transform(self, stage_options=None, **options) -> None:
        """Lower the converted stages in place, in stage order, as one
        connected program, for the hardware ``config`` names.

        Each stage runs the passes up to the layout decision
        (``pipeline.transform``) at its example inputs: a stage takes the
        cache formats the stages before it stored the buffers it writes in
        (``cache_formats``), so the first stage to transform a shared state
        sets its format, and an op reading a constant in another form asks
        for it through a view.  A stage that attends a cache goes ahead of
        one that only writes it.  Over all the stages at once, a value read
        by slices stepping along its last dim is then computed in the order
        that makes them contiguous, its producers' weights and the state
        buffers it reaches reordered with it (``reorder_stepped_reads``),
        when the target's units cannot read such a slice
        (``Backend.reads_stepped_last_dim``).
        One decision over all the stages then stores each constant once, in
        a form decided from every op reading it
        (``decide_stored_layouts``).  Each stage then runs the passes
        after it (``finish_transform``), the host preprocessing of a stage
        that asks for it moves out of its graph
        (``Stage.host_preprocessing``), and the tensors the stages still
        hold apart are stored once, in one form and under one name
        (``share_weights``), as ``stored`` records.  A stage with
        dynamic dimensions keeps a copy of its converted graph, which
        ``run`` and ``compile`` lower at another input shape with these
        settings.

        Args:
            stage_options: ``pipeline.transform`` options by stage name,
                beside ``options``; None for none.
            **options: ``pipeline.transform`` options every stage takes
                (``keep_fp32``, ``host_scalars``), beside the
                program's ``config`` and ``model_dtype``.

        Raises:
            RuntimeError: The program is not converted, or is transformed
                already.
        """
        if not self.converted:
            raise RuntimeError("transform takes a converted program")
        if self.transformed:
            raise RuntimeError("The program is transformed already")
        names = list(self.stages)
        share_state([self.graphs[name] for name in names])
        handed = self._handed_over()
        self._options = dict(options)
        self._stage_options = {
            name: dict(own) for name, own in (stage_options or {}).items()
        }
        self.stored = StoredWeights()
        for name in names:
            if self.stages[name].dynamic_shapes is not None:
                self._exported[name] = _copy_graph(self.graphs[name])
        for name in names:
            stage = self.stages[name]
            self._examples[name] = (stage.args, stage.kwargs or {})
        followers_last = sorted(
            names, key=lambda name: not chooses_cache_format(self.graphs[name])
        )
        for name in followers_last:
            self._transform_graph(
                name, self.graphs[name], *self._examples[name]
            )
        self.stored.state_orders = self._reorder_stepped_reads(
            [self.graphs[name] for name in names], None
        )
        decide_stored_layouts(
            [self.graphs[name] for name in names],
            self.stored,
            self._transposing_loads(),
        )
        for name in names:
            finish_transform(self.graphs[name], self.config)
        for name in names:
            if self.stages[name].host_preprocessing:
                self._move_preprocessing_out(name)
        share_weights({name: self.graphs[name] for name in names}, self.stored)
        self._warn_of_lost_states(handed)
        for name in names:
            args, kwargs = self._examples[name]
            self._lowered[name] = {_shapes(args, kwargs): self.graphs[name]}
        self.transformed = True

    def _handed_over(self) -> list:
        """What the converted stages leave for each other: ``(writer, reader,
        target, tensor)`` of each state that one writes and another one reads:
        its name in the reader, and the model's own tensor."""
        written = {
            name: set(map(id, own.values()))
            for name, own in written_state(self).items()
        }
        return [
            (writer, reader, target, fetch_attr(graph, target))
            for reader, graph in self.graphs.items()
            for target in sorted(read_buffers(graph.graph))
            for writer, tensors in written.items()
            if writer != reader and self._tensors(reader, [target]) <= tensors
        ]

    def _tensors(self, stage: str, targets) -> set:
        """The identities of stage ``stage``'s buffers ``targets``."""
        return {id(fetch_attr(self.graphs[stage], t)) for t in targets}

    def _warn_of_lost_states(self, handed) -> None:
        """Warn of each state that a stage does not see as another one leaves
        it: of the buffers that it reads for it now, the other one writes none,
        or no stage writes one of them.

        Args:
            handed: ``_handed_over`` of the converted stages.
        """
        written = {
            name: self._tensors(name, written_buffers(graph.graph))
            for name, graph in self.graphs.items()
        }
        for writer, reader, target, tensor in handed:
            graph = self.graphs[reader].graph
            record = self._formats.get(tensor, StoredState())
            formats = record.formats or ()
            parts = {target}.union(*map(format_buffers, formats))
            parts &= {node.target for node in graph.find_nodes(op="get_attr")}
            tensors = self._tensors(reader, parts)
            is_seen = tensors & written[writer]
            if tensors and not (
                is_seen and tensors <= set().union(*written.values())
            ):
                logger.warning(
                    f"{reader} does not see what {writer} writes into its "
                    f"state {target}: it reads {', '.join(sorted(parts))}"
                )

    def _reorder_stepped_reads(self, graphs, decided) -> dict:
        """Run ``reorder_stepped_reads`` on ``graphs`` with ``decided`` for
        a target whose units read no slice stepping along the last dim
        (``Backend.reads_stepped_last_dim``), and return the state orders
        it decides; an empty dict, with ``graphs`` unchanged, for any other
        target or a config that models no hardware."""
        config = self.config
        if config is None or config.pe_array_size is None:
            return {}
        backend = config.backend()
        if backend.reads_stepped_last_dim:
            return {}
        return reorder_stepped_reads(
            graphs, decided, backend.may_part, backend.dim_order_relation
        )

    def _transposing_loads(self) -> bool:
        """Whether the target's GEMM loads may transpose a stored weight
        (``Backend.transposing_weight_loads``); True with no hardware."""
        if self.config is None or self.config.pe_array_size is None:
            return True
        return self.config.backend().transposing_weight_loads

    def _transform_graph(self, name: str, graph: GraphModule, args, kwargs):
        """Run ``pipeline.transform`` on stage ``name``'s ``graph`` at
        ``args`` and ``kwargs``, with ``transform``'s settings, and keep the
        cache formats and state layouts it stores first.  The graph takes
        the layout the stages before it stored each of its state buffers in
        (``meta[STATE_LAYOUTS]``, which a backend's ``transform`` keeps and
        adds the ones it chooses to), the buffers an earlier stage's
        transform added among them (a split cache's stored formats, which a
        prefill adopts: ``store_prompt_chunks``), then holds each buffer
        stored in another layout in the one tensor the program keeps it in
        (``_hold_relaid``)."""
        held = {
            target: fetch_attr(graph, target)
            for target in sorted(graph.meta.get(STATE_BUFFERS, ()))
        }
        stored = {
            target: self._formats[tensor]
            for target, tensor in held.items()
            if tensor in self._formats
        }
        added = {k: v for k, v in self._formats.items() if isinstance(k, str)}
        graph.meta[STATE_LAYOUTS] = {
            target: record.layout
            for target, record in {**added, **stored}.items()
            if record.layout is not None
        }
        transform(
            graph,
            args,
            kwargs,
            cache_formats=_formats_written(graph, stored),
            config=self.config,
            model_dtype=self.model_dtype,
            **self._options,
            **self._stage_options.get(name, {}),
        )
        for cache, fmt in (graph.meta.get("cache_formats") or {}).items():
            record = self._formats.setdefault(held[cache], StoredState())
            if record.formats is None:
                record.formats = fmt
        self._hold_relaid(graph, held)

    def _hold_relaid(self, graph: GraphModule, held) -> None:
        """Point transformed ``graph`` at the one tensor the program keeps
        state buffer in when it is stored in another order than its logical
        one (``meta[STATE_LAYOUTS]``): the copy the first stage to store it
        so made.  ``held`` maps each buffer ``graph`` held before
        ``transform`` to the model's tensor; a buffer the transform added
        has none.  A buffer in its logical order, or one the transform no
        longer holds (``_held_now``), is left as it is.  Removes
        ``meta[STATE_LAYOUTS]`` from ``graph``.

        Raises:
            NotImplementedError: ``graph`` holds a state buffer in another
                layout, shape or dtype than an earlier stage stored it in.
        """
        # The key only carries the layouts into and out of the transform:
        # from here on the records (``_formats``) are their one owner.
        for target, layout in graph.meta.pop(STATE_LAYOUTS, {}).items():
            now = _held_now(graph, target)
            if now is None:
                continue
            layout = tuple(layout)
            key = held.get(target, target)
            record = self._formats.setdefault(key, StoredState())
            if record.layout is None:
                record.layout = layout
            first = record.held if record.held is not None else now
            if (layout, now.shape, now.dtype) != (
                record.layout,
                first.shape,
                first.dtype,
            ):
                raise NotImplementedError(
                    f"{target}: stored {layout} {tuple(now.shape)} "
                    f"{now.dtype} by one stage and {record.layout} "
                    f"{tuple(first.shape)} {first.dtype} by another"
                )
            if layout == tuple(range(len(layout))):
                continue
            if record.held is None:
                record.source, record.held = held.get(target), now
                continue
            owner, _, attribute = target.rpartition(".")
            parent = graph.get_submodule(owner) if owner else graph
            setattr(parent, attribute, record.held)

    def relaid_state(self) -> Dict[torch.Tensor, torch.Tensor]:
        """Which state tensors of the model do the lowered stages hold in
        another tensor -- a copy a backend stored in another layout
        (``meta[STATE_LAYOUTS]``) -- and in which: ``{model tensor: the
        stages' tensor}``, empty before ``transform``.  A buffer a
        transform added has no tensor of the model's."""
        return {
            record.source: record.held
            for record in self._formats.values()
            if record.source is not None and record.held is not None
        }

    def held_state(self, tensor) -> Optional[torch.Tensor]:
        """What the lowered stages hold in the place of the model's state
        ``tensor``, in the model's own order; None for a cache they store in
        another format (``meta["cache_formats"]``)."""
        record = self._formats.get(tensor, StoredState())
        if record.formats is not None:
            return None
        held = tensor if record.held is None else record.held
        order = self.stored.state_orders.get(id(held))
        if order is not None:
            places = torch.tensor(order.order, device=held.device).argsort()
            held = held.index_select(order.dim, places)
        if record.held is not None:
            held = held.permute(*torch.tensor(record.layout).argsort().tolist())
        return held

    def _move_preprocessing_out(self, name: str) -> None:
        """Move the ops stage ``name``'s first input goes through before its
        first computation out of its lowered graph, into its preprocessor
        (``extract_input_preprocessor``); its graph is compiled on the
        preprocessed example."""
        _, preprocess = extract_input_preprocessor(self.graphs[name])
        self._preprocessors[name] = preprocess
        args, kwargs = self._examples[name]
        self._examples[name] = ((preprocess(args[0]), *args[1:]), kwargs)

    def _lowered_graph(self, name: str, args, kwargs) -> GraphModule:
        """Stage ``name``'s graph lowered for inputs of the shapes of
        ``args`` and ``kwargs``: one lowered before, or a copy of its
        converted graph lowered now as ``transform`` lowered the stages, at
        those inputs, which holds the state buffers in the order the
        program decided (``reorder_stepped_reads``), stores each constant
        in the form it decided (``decide_stored_layouts``), adopts the
        tensors and names the program holds and changes no graph lowered
        before (``StoredWeights.adopt``).

        Raises:
            ValueError: The stage's export does not take those shapes.
            NotImplementedError: The host preprocesses the stage's input,
                or the graph reads a reordered state buffer in the model's
                order.
        """
        shapes = _shapes(args, kwargs)
        lowered = self._lowered[name]
        if shapes in lowered:
            return lowered[shapes]
        if name in self._preprocessors:
            raise NotImplementedError(
                f"stage {name} at another input shape: its input's host "
                "preprocessing is taken at the example's"
            )
        _check_exported_range(name, self.stages[name], args, kwargs)
        graph = _copy_graph(self._exported[name])
        self._transform_graph(name, graph, args, kwargs)
        self._reorder_stepped_reads([graph], self.stored.state_orders)
        decide_stored_layouts([graph], self.stored, self._transposing_loads())
        finish_transform(graph, self.config)
        self.stored.adopt(graph, name)
        lowered[shapes] = graph
        return graph

    def compile(
        self,
        output_dirs: Mapping[str, str],
        inputs: Optional[Mapping[str, Inputs]] = None,
        *,
        replay: Optional[Mapping[str, Any]] = None,
        **options,
    ) -> Dict[str, object]:
        """Compile the lowered stages ``output_dirs`` names, in stage order
        (``pipeline.compile``), each into its directory, as one connected
        program with the ones compiled before.

        Each stage compiles the graph lowered for its inputs (``run``).  Its
        DRAM is planned with the stages compiled before it (``plan_memory``'s
        ``planned``): a tensor an earlier one holds -- a weight, a cache, an
        input a training step's stages share -- keeps its address, and
        nothing else overlaps their DRAM.  The first stage to stack a group
        of sibling linears decides that their weights are stored stacked,
        and a later stage reads its window of the stack (op fusion's
        ``earlier``).

        Args:
            output_dirs: Each stage's output directory, by name.
            inputs: The inputs to compile a stage for, ``(args, kwargs)`` by
                name, as ``run`` takes them; a stage not named compiles for
                its example's.
            replay: The kernels each stage replays, by stage name
                (``codegen/fusion``); a stage not named replays
                none.
            **options: ``pipeline.compile`` options every stage takes,
                beside the program's ``config``.

        Returns:
            What each stage's compile returns (``pipeline.compile``), by
            name.

        Raises:
            RuntimeError: The program is not transformed.
            ValueError: ``output_dirs`` names no stage of the program.
        """
        if not self.transformed:
            raise RuntimeError("compile takes a transformed program")
        unknown = set(output_dirs) - set(self.stages)
        if unknown:
            raise ValueError(f"no stages {sorted(unknown)} in the program")
        names = [name for name in self.stages if name in output_dirs]
        models = {}
        for name in names:
            if inputs is not None and name in inputs:
                args, kwargs = inputs[name]
                if name in self._preprocessors:
                    args = (self._preprocessors[name](args[0]), *args[1:])
            else:
                args, kwargs = self._examples[name]
            graph = self._lowered_graph(name, args, kwargs)
            flat, _ = tree_flatten((args, kwargs))
            models[name] = compile(
                graph,
                args,
                kwargs,
                output_dir=output_dirs[name],
                planned=tuple(self._planned),
                replay=(replay or {}).get(name),
                name=name,
                config=self.config,
                **options,
            )
            self._installed.add(graph)
            self._planned.append((graph, flat))
        return models


def _has_empty_operand(node) -> bool:
    """Whether ``node``, an ATen op of a shape-propagated graph, has a tensor
    operand whose size at the propagated inputs is known to be zero; an
    operand of a data-dependent size may hold elements."""
    if not isinstance(node.target, torch._ops.OpOverload):
        return False
    return any(
        isinstance(getattr(operand, "value", None), torch.Tensor)
        and statically_known_true(operand.value.numel() == 0)
        for operand in node.all_input_nodes
    )


def _writes_nothing(node) -> bool:
    """Whether ``node``, a write of a state, writes no element of it: an op
    with an empty operand (``_has_empty_operand``: an ``index_copy_`` of no
    positions, a ``copy_`` into an empty slice), or a ``copy_`` storing a
    buffer's own contents back into it through functional writes
    (``FUNCTIONAL_WRITES``) that each have one, as a prompt's tail of no
    positions is written into a residual."""
    if _has_empty_operand(node):
        return True
    if node.target is not torch.ops.aten.copy_.default:
        return False
    destination, source = node.args[:2]
    while source.target in FUNCTIONAL_WRITES and _has_empty_operand(source):
        source = source.args[0]
    return source.op == "get_attr" and source.target == destination.target


def written_state(program: Program) -> Dict[str, Dict[str, torch.Tensor]]:
    """Which tensors does each stage write in place, by stage name:
    ``{its buffer's target: the tensor}``.  Each stage's shapes are
    propagated on its example inputs first (``Program.example_inputs``), so
    a write sized by a dynamic dimension takes the size those inputs give
    it; a write of no elements there (``_writes_nothing``) writes no
    tensor."""
    written = {}
    for name in program.stages:
        graph = program.graphs[name]
        flat, _ = tree_flatten(program.example_inputs(name))
        ShapeProp(graph).propagate(*map(fake_like, flat))
        written[name] = {
            target: fetch_attr(graph, target)
            for node in graph.graph.nodes
            for target in buffers_written_by(node)
            if not _writes_nothing(node)
        }
    return written
