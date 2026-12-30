import copy
import logging
import math
import operator
import os
import types
from collections import OrderedDict
from dataclasses import asdict, replace
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import torch
from torch import Tensor
from torch.ao.quantization.fx.utils import assert_and_get_unique_device
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._pytree import tree_map
from torch.fx import Graph, GraphModule, Node, map_arg
from torchao.quantization.pt2e import FakeQuantizeBase, ObserverOrFakeQuantize
from torchao.quantization.pt2e.qat_utils import _fuse_conv_bn_qat
from torchao.quantization.pt2e.quantizer import (
    EdgeOrNode,
    QuantizationSpecBase,
)
from torchao.utils import _assert_and_get_unique_device

from voyager_compiler.export_utils import (
    create_getattr_from_value,
    export_model,
    rewrite_gemms,
)
from voyager_compiler.ops import (
    is_conv2d,
    is_gemm_op,
    is_grouped_mm,
    is_linear,
    is_matmul,
)
from voyager_compiler.quantization import ops
from voyager_compiler.quantization.fake_quantize import (
    DirectCastFakeQuantize,
    FusedAmaxObsFakeQuantize,
    GroupWiseAffineFakeQuantize,
    MXFakeQuantize,
    _DerivedObserverOrFakeQuantize,
    calculate_global_scale,
)
from voyager_compiler.quantization.dtypes import (
    bfloat16_values,
    parse_dtype,
    stored_dtype_name,
)
from voyager_compiler.quantization.quantizer.quantizer import (
    DerivedQuantizationSpec,
    QScheme,
    QuantizationSpec,
)
from voyager_compiler.quantization.quantizer.xnnpack_quantizer import (
    XNNPACKQuantizer,
)
from voyager_compiler.quantization.quantizer.xnnpack_quantizer_utils import (
    QuantizationConfig,
    _set_ch_axis,
)
from voyager_compiler.shape_prop import (
    OWNER,
    RUN_TIME_WEIGHT_QUANTIZE,
    VALUE_DEPENDENT_SHAPE,
    ShapeProp,
    buffers_written_by,
    fetch_attr,
    get_arg_value,
    share_state,
    state_buffers,
    written_buffers,
)

logger = logging.getLogger(__name__)


def _create_obs_or_fq_from_qspec(quantization_spec, obs_or_fq_map, is_qat):
    """Create observer or fake quantize objects based on quantization spec

    Args:
       quantization_spec: used to store parameters to create the observer or
           fake quantizer
       obs_or_fq_map: this is a map from edge/output to the corresponding
           observer/fake_quant instance, it may be reused for different
           edge/output depending on configuration
    """
    if quantization_spec is None:
        return None
    if isinstance(quantization_spec, DerivedQuantizationSpec):
        kwargs = {
            "dtype": quantization_spec.dtype,
            "derive_qparams_fn": quantization_spec.derive_qparams_fn,
        }
        edge_or_nodes = quantization_spec.derived_from
        obs_or_fqs = [obs_or_fq_map[k] for k in edge_or_nodes]
        kwargs["obs_or_fqs"] = obs_or_fqs
        return _DerivedObserverOrFakeQuantize.with_args(**kwargs)()

    assert isinstance(quantization_spec, QuantizationSpec)
    observer_or_fake_quant_ctr = quantization_spec.observer_or_fake_quant_ctr
    kwargs_dict = asdict(quantization_spec)
    kwargs = copy.deepcopy(kwargs_dict)
    kwargs.pop("observer_or_fake_quant_ctr")
    return observer_or_fake_quant_ctr.with_args(**kwargs)()


# Spec fields torchao's implicit sharing does not compare, but that the
# readers of one tensor must agree on to share a fake-quant.
_SHARED_FIELDS = (
    "amax_history_len",
    "block_size",
    "power_2_scale",
    "scale_dtype",
    "outlier_threshold",
    "outlier_pct",
    "rht_axis",
    "stochastic_rounding",
    "global_scale",
)


def get_obs_or_fq_map(
    edge_or_node_to_group_id: Dict[EdgeOrNode, int],
    edge_or_node_to_qspec: Dict[EdgeOrNode, QuantizationSpecBase],
    is_qat: bool,
) -> Dict[EdgeOrNode, ObserverOrFakeQuantize]:
    """Generates the EdgeOrNode to observer/fake_quant instances
    Makes sure that for EdgeOrNode that has the same group_id should have the
    same observer or fake quant instances
    """
    obs_or_fq_map: Dict[EdgeOrNode, ObserverOrFakeQuantize] = {}
    group_id_to_obs_or_fq: Dict[Tuple, ObserverOrFakeQuantize] = {}
    for edge_or_node, qspec in edge_or_node_to_qspec.items():
        # torchao's union-find groups readers by its own spec attributes
        # only; split each group by the fields it does not compare, and by
        # what a scale is derived from: a bias that two GEMMs read has the
        # scale of each one's input.
        group_id = (edge_or_node_to_group_id[edge_or_node],) + tuple(
            getattr(qspec, field, None) for field in _SHARED_FIELDS
        )
        if isinstance(qspec, DerivedQuantizationSpec):
            sources = (obs_or_fq_map[edge] for edge in qspec.derived_from)
            group_id += tuple(id(source) for source in sources)
        if group_id not in group_id_to_obs_or_fq:
            # TODO: maybe edge_or_node_to_qspec should be
            # edge_or_node_to_root_qspec, this will simplify the implementation
            # for _create_obs_or_fq_from_qspec
            group_id_to_obs_or_fq[group_id] = _create_obs_or_fq_from_qspec(
                qspec, obs_or_fq_map, is_qat
            )
        obs_or_fq_map[edge_or_node] = group_id_to_obs_or_fq[group_id]
    return obs_or_fq_map


_SDPA = torch.ops.aten.scaled_dot_product_attention.default
_GROUPED_MM = torch.ops.aten._grouped_mm.default
_GROUPED_MM_FP32 = torch.ops.quantized_ops.grouped_mm.default
# Dropouts, each taking ``(input, p, train)``.
_DROPOUTS = (
    torch.ops.aten.dropout.default,
    torch.ops.aten.dropout_.default,
    torch.ops.aten.feature_dropout.default,
    torch.ops.aten.feature_dropout_.default,
)


def get_microscaling_quantizer(
    activation: Optional[QuantizationSpec],
    weight: Optional[QuantizationSpec],
    error: Optional[QuantizationSpec] = None,
    random_hadamard_transform: Tuple[str, ...] = (),
):
    # Microscaling performs quantization along the reduction dimension
    act_qspec = _set_ch_axis(activation, 1)
    weight_qspec = _set_ch_axis(weight, 1)
    qconfig_conv2d = QuantizationConfig(
        act_qspec, None, weight_qspec, None, error=error
    )

    act_qspec = _set_ch_axis(activation, -1)
    weight_qspec = _set_ch_axis(weight, -1)
    qconfig_linear = QuantizationConfig(
        act_qspec,
        None,
        weight_qspec,
        None,
        error=error,
        random_hadamard_transform=random_hadamard_transform,
    )

    act0_qspec = _set_ch_axis(activation, -1)
    act1_qspec = _set_ch_axis(activation, -2)
    # Training GEMMs pick specs by operand type; with an error spec, a
    # matmul operand that views a parameter takes the weight's.  A matmul
    # with no operand types (an inference graph) gives its second operand
    # this weight spec, which contracts, and is blocked, along axis -2.
    qconfig_matmul = QuantizationConfig(
        act0_qspec,
        None,
        act1_qspec if error is None else _set_ch_axis(weight, -2),
        None,
        error=error,
        random_hadamard_transform=random_hadamard_transform,
    )
    qconfig_grouped = QuantizationConfig(
        act_qspec, None, _set_ch_axis(weight, -2), None, error=error
    )
    # Attention's key and value are activations, whatever the error spec.
    qconfig_sdpa = QuantizationConfig(act0_qspec, None, act1_qspec, None)

    return (
        XNNPACKQuantizer()
        .set_object_type(torch.ops.aten.conv2d.default, qconfig_conv2d)
        .set_object_type(torch.ops.aten.linear.default, qconfig_linear)
        .set_object_type(torch.ops.aten.matmul.default, qconfig_matmul)
        .set_object_type(_GROUPED_MM, qconfig_grouped)
        .set_object_type(_GROUPED_MM_FP32, qconfig_grouped)
        .set_object_type(_SDPA, qconfig_sdpa)
        .set_object_type(MX_OP_MAPPING[_SDPA], qconfig_sdpa)
    )


def get_per_channel_act_quantizer(
    input_activation: Optional[QuantizationSpec],
    output_activation: Optional[QuantizationSpec],
    weight: Optional[QuantizationSpec],
    bias: Optional[QuantizationSpec],
):
    # Convolution layer only support per-tensor activation quantization
    act_qspec = replace(input_activation, qscheme=QScheme.PER_TENSOR_SYMMETRIC)
    qconfig_conv2d = QuantizationConfig(
        act_qspec, output_activation, weight, bias
    )

    # Perform quantization along the outer dimension
    act_qspec = replace(input_activation, ch_axis=-2)
    qconfig_linear = QuantizationConfig(
        act_qspec, output_activation, weight, bias
    )

    act0_qspec = replace(input_activation, ch_axis=-2)
    act1_qspec = replace(input_activation, ch_axis=-1)
    qconfig_matmul = QuantizationConfig(
        act0_qspec, output_activation, act1_qspec, None
    )
    # Nor do experts: which token is in a row changes from run to run.
    qconfig_grouped = _grouped_config(qconfig_conv2d)

    return (
        XNNPACKQuantizer()
        .set_object_type(torch.ops.aten.conv2d.default, qconfig_conv2d)
        .set_object_type(torch.ops.aten.linear.default, qconfig_linear)
        .set_object_type(torch.ops.aten.matmul.default, qconfig_matmul)
        .set_object_type(_GROUPED_MM, qconfig_grouped)
        .set_object_type(_GROUPED_MM_FP32, qconfig_grouped)
    )


def _grouped_config(linear: QuantizationConfig) -> QuantizationConfig:
    """How the experts of a mixture are quantized: as a linear, whose weight
    has its features first.  Theirs has them last, and they have no bias."""
    weight = linear.weight
    if weight is not None and weight.qscheme == QScheme.PER_CHANNEL_SYMMETRIC:
        weight = replace(weight, ch_axis=-1)
    return replace(linear, weight=weight, bias=None)


def derive_bias_qparams_fn(
    obs_or_fqs: List[ObserverOrFakeQuantize],
) -> Tuple[Tensor, Tensor]:
    assert len(obs_or_fqs) == 2, (
        "Expecting two obs/fqs, one for activation and one for weight, "
        "got: {}".format(len(obs_or_fqs))
    )
    act_obs_or_fq = obs_or_fqs[0]
    weight_obs_or_fq = obs_or_fqs[1]
    act_scale = act_obs_or_fq.calculate_qparams()
    weight_scale = weight_obs_or_fq.calculate_qparams()
    return act_scale * weight_scale.flatten()


def get_default_quantizer(
    input_activation: Optional[str] = None,
    output_activation: Optional[str] = None,
    weight: Optional[str] = None,
    bias: Optional[str] = None,
    error: Optional[str] = None,
    random_hadamard_transform: Tuple[str, ...] = (),
    **kwargs: Any,
) -> XNNPACKQuantizer:
    """Build a quantizer for conv2d, linear and matmul from spec strings.

    Args:
        input_activation: Spec for GEMM inputs, or None.
        output_activation: Spec for GEMM outputs, or None.
        weight: Spec for weights, or None.
        bias: Dtype the bias is quantized to, with the product of its GEMM's
            input and weight scales, and added before the GEMM's result is
            scaled back.
        error: Spec for gradients, or None.  Each GEMM of a model
            ``prepare_training`` prepares gives its operands the spec of
            their type: activation, weight or error.
        random_hadamard_transform: GEMM kinds -- ``"fprop"``, ``"dgrad"``,
            ``"wgrad"`` -- whose operands are rotated before quantizing;
            microscaling specs only.
        **kwargs: Ignored.

    Returns:
        The configured quantizer.

    Raises:
        ValueError: ``random_hadamard_transform`` is set with specs that are
            not microscaling.
    """
    input_activation, output_activation, weight, error = (
        None if spec is None else QuantizationSpec.from_str(spec)
        for spec in (input_activation, output_activation, weight, error)
    )
    scaled = (QScheme.PER_TENSOR_SYMMETRIC, QScheme.PER_CHANNEL_SYMMETRIC)
    # We will specify derived_from later in the quantizer.  A bias is scaled,
    # by its GEMM's input and weight scales, only when both are statically
    # quantized; otherwise it is left alone.
    if not all(
        spec is not None and spec.qscheme in scaled
        for spec in (input_activation, weight)
    ):
        bias = None
    else:
        bias = DerivedQuantizationSpec(
            derived_from=None,
            derive_qparams_fn=derive_bias_qparams_fn,
            dtype=bias,
        )

    if any(
        spec is not None and spec.qscheme == QScheme.MICROSCALING
        for spec in (input_activation, weight)
    ):
        return get_microscaling_quantizer(
            input_activation, weight, error, random_hadamard_transform
        )

    if random_hadamard_transform:
        raise ValueError(
            "The random Hadamard transform supports microscaling specs only"
        )

    if weight is not None and weight.qscheme == QScheme.PER_CHANNEL_SYMMETRIC:
        assert weight.ch_axis == 0, (
            "Per-channel weight quantization only supports quantizing output "
            "channel dimension (dim=0)."
        )

    if (
        input_activation is not None
        and input_activation.qscheme == QScheme.PER_CHANNEL_SYMMETRIC
    ):
        return get_per_channel_act_quantizer(
            input_activation, output_activation, weight, bias
        )

    qconfig = QuantizationConfig(
        input_activation, output_activation, weight, bias, error=error
    )
    # Training GEMMs pick specs by operand type; with an error spec, a
    # matmul operand that views a parameter takes the weight's.
    qconfig_matmul = QuantizationConfig(
        input_activation,
        output_activation,
        input_activation if error is None else weight,
        None,
        error=error,
    )
    return (
        XNNPACKQuantizer()
        .set_object_type(torch.ops.aten.conv2d.default, qconfig)
        .set_object_type(torch.ops.aten.linear.default, qconfig)
        .set_object_type(torch.ops.aten.matmul.default, qconfig_matmul)
        .set_object_type(_GROUPED_MM, _grouped_config(qconfig))
        .set_object_type(_GROUPED_MM_FP32, _grouped_config(qconfig))
    )


def prepare_pt2e(model, quantizer, args=None, kwargs=None, dynamic_shapes=None):
    from torchao.quantization.pt2e import prepare
    from torchao.quantization.pt2e.quantize_pt2e import prepare_pt2e

    # replace the default implementation of _create_obs_or_fq_from_qspec
    prepare._get_obs_or_fq_map = get_obs_or_fq_map

    if not isinstance(model, GraphModule):
        model = export_model(model, args, kwargs, dynamic_shapes=dynamic_shapes)
    # The quantizer annotates GEMMs as linear, matmul and convolutions.
    rewrite_gemms(model)

    model = prepare_pt2e(model, quantizer)
    # Both device lookups are memoized on the module they are given; the
    # intermediate graph prepare passes in would keep every parameter alive.
    assert_and_get_unique_device.cache_clear()
    _assert_and_get_unique_device.cache_clear()
    # An observer of a buffer the graph writes stands at its get_attr, ahead
    # of the writes; at its first reader it sees what that reader reads.
    _check_written_buffer_observers(model)
    model = sink_obs_or_fq(model)
    _drop_unsupported_outlier_filters(model)
    return model


def _is_obs_or_fq(node: Node) -> bool:
    """Whether ``node`` calls an observer / fake-quant ``prepare_pt2e``
    inserted."""
    return node.op == "call_module" and "activation_post_process" in str(
        node.target
    )


def _drop_unsupported_outlier_filters(model: GraphModule) -> None:
    """Have what no sparse unit can read quantized with its outliers.

    The outliers of an operand are a sparse matrix, which the unit multiplies
    with a dense one.  So a linear or a matmul has one operand with a filter,
    the first one that asks for it, and what any other op reads has none, nor
    has a batch of matrices that each meet another one.  A single row goes to
    the matrix-vector unit, which reads no sparse matrix.  A warning names each
    value whose filter is dropped.

    Args:
        model: The prepared graph, not calibrated yet.
    """

    def filter_of(node):
        if not isinstance(node, Node) or not _is_obs_or_fq(node):
            return None
        fake_quant = model.get_submodule(node.target)
        is_mx = isinstance(fake_quant, MXFakeQuantize)
        has_filter = is_mx and fake_quant.outlier_threshold is not None
        return fake_quant if has_filter else None

    def shape_of(node):
        while _is_obs_or_fq(node):
            node = node.args[0]
        return node.meta["val"].shape

    def has_batch(node):
        return math.prod(shape_of(node)[:-2]) > 1

    def cannot_read_sparse(user, node):
        if not (is_linear(user) or is_matmul(user)):
            return True
        first, second = user.args[:2]
        if second is node and filter_of(first) is not None:
            return True
        if math.prod(shape_of(first)[:-1]) == 1:
            return True
        return is_matmul(user) and has_batch(first) and has_batch(second)

    for node in model.graph.find_nodes(op="call_module"):
        fake_quant = filter_of(node)
        if fake_quant is None:
            continue
        readers = [u.name for u in node.users if cannot_read_sparse(u, node)]
        if not readers:
            continue
        logger.warning(
            f"{node.args[0].name} is quantized with its outliers: "
            f"{', '.join(readers)} cannot read them as a sparse matrix, which "
            "only a linear or a matmul of several rows does, of one operand "
            "and one matrix"
        )
        fake_quant.outlier_pct = fake_quant.outlier_threshold = None


def _check_written_buffer_observers(model: GraphModule) -> None:
    """Refuse an observer of a written buffer whose readers stand on both
    sides of a write: one quantized copy cannot serve both.

    Raises:
        NotImplementedError: Such an observer, naming it and the write.
    """
    graph = model.graph
    order = {n: i for i, n in enumerate(graph.nodes)}
    written = written_buffers(graph)
    for node in graph.nodes:
        source = node.args[0] if _is_obs_or_fq(node) and node.args else None
        if (
            not isinstance(source, Node)
            or source.op != "get_attr"
            or source.target not in written
            or not node.users
        ):
            continue
        first = min(order[user] for user in node.users)
        last = max(order[user] for user in node.users)
        for writer in graph.nodes:
            if not first < order[writer] < last:
                continue
            if source.target in buffers_written_by(writer):
                raise NotImplementedError(
                    f"'{node.name}' observes '{source.target}' for readers "
                    f"before and after '{writer.name}' writes it"
                )


def prepare_qat_pt2e(model: GraphModule, quantizer) -> GraphModule:
    """Prepare a graph for QAT with each conv-BN fold simulated.

    Every batch norm must follow a conv2d that feeds nothing else; torchao
    rewrites each pair into the simulated fold: the weight is scaled by the
    BN factor ``s = gamma / sqrt(running_var + eps)`` before its fake-quant,
    the conv output is divided by ``s``, and the batch norm keeps
    normalizing with batch statistics.  A conv without a bias first gets a
    zero buffer as one, so the quantizer annotates the bias the fold will
    produce.

    Args:
        model: Graph exported in training mode.
        quantizer: Annotates the rewritten graph.

    Returns:
        The prepared graph, whose ``train()`` and ``eval()`` do nothing:
        ``set_training`` sets its mode.

    Raises:
        ValueError: A batch norm does not follow a conv2d alone, or its
            momentum or eps is not 0.1 or 1e-5, the values torchao's
            rewrite writes into the graph.
    """
    graph = model.graph
    for bn in list(graph.nodes):
        if bn.target != torch.ops.aten.batch_norm.default:
            continue
        conv = bn.args[0]
        if conv.target != torch.ops.aten.conv2d.default or len(conv.users) > 1:
            raise ValueError(f"{bn} does not follow a conv2d alone")
        momentum, eps = bn.args[6], bn.args[7]
        if (momentum, eps) != (0.1, 1e-5):
            raise ValueError(
                f"{bn} has momentum {momentum} and eps {eps}; the QAT fold "
                "supports only 0.1 and 1e-5"
            )
        if get_arg_value(conv, 2, "bias") is not None:
            continue
        weight = conv.args[1]
        value = fetch_attr(model, weight.target)
        with graph.inserting_before(conv):
            bias = create_getattr_from_value(
                model,
                graph,
                weight.target + "_bias",
                value.new_zeros(value.shape[0]),
            )
        conv.args = conv.args[:2] + (bias,) + conv.args[3:]
    model.recompile()

    # torchao traces its patterns on random inputs; the caller's random
    # stream stays as it was.
    with torch.random.fork_rng():
        _fuse_conv_bn_qat(model)
    # The rewrite builds each conv's zero bias in the dtype it was traced in.
    for conv in graph.nodes:
        if conv.target != torch.ops.aten.conv2d.default:
            continue
        bias = get_arg_value(conv, 2, "bias")
        if bias is None or bias.target != torch.ops.aten.zeros_like.default:
            continue
        bias.update_kwarg("dtype", None)
    model = prepare_pt2e(model, quantizer)

    def _eval(self, mode: bool = True):
        return self

    model.eval = types.MethodType(_eval, model)
    model.train = types.MethodType(_eval, model)
    return model


def set_batch_norm_training(model: GraphModule, training: bool) -> None:
    """Set whether ``model``'s batch norms normalize with batch statistics.

    ``train()`` and ``eval()`` do not reach the ops of an exported graph, so
    this sets each batch norm's ``training`` argument.  Out of training a
    batch norm normalizes with its running statistics and leaves them
    unchanged.

    Args:
        model: Exported graph, rewritten in place.
        training: Whether the batch norms use batch statistics.
    """
    for node in model.graph.nodes:
        if node.target == torch.ops.aten.batch_norm.default:
            node.update_arg(5, training)
    model.recompile()


def set_training(model: GraphModule, training: bool) -> None:
    """Switch ``model``'s dropouts and batch norms between training and eval.

    Out of training a dropout passes its input through.  Attention's dropout
    probability is fixed when the graph is exported; it is kept in the
    node's meta and restored for training.  Batch norms switch as
    ``set_batch_norm_training`` switches them.

    Args:
        model: Exported graph, rewritten in place.
        training: Whether the ops behave as in training.
    """
    for node in model.graph.nodes:
        if node.target in _DROPOUTS:
            node.update_arg(2, training)
        elif node.target == _SDPA and len(node.args) > 4:
            dropout_p = node.meta.setdefault("dropout_p", node.args[4])
            node.update_arg(4, dropout_p if training else 0.0)
    set_batch_norm_training(model, training)


def _get_module(
    node: Node, named_modules: Dict[str, torch.nn.Module]
) -> Optional[torch.nn.Module]:
    """
    If `node` refers to a call_module node, return the module, else None.
    """
    if node.op == "call_module" and str(node.target) in named_modules:
        return named_modules[str(node.target)]
    else:
        return None


def _replace_observer_with_quantize_dequantize_node_decomposed(
    model: torch.fx.GraphModule,
    node: Node,
    modules: Dict[str, torch.nn.Module],
    output_dtype: Optional[str],
    float_accumulation: Optional[torch.dtype],
):
    graph = model.graph
    assert modules is not None
    assert isinstance(node.target, str)
    activation_post_process = modules[node.target]
    device = assert_and_get_unique_device(activation_post_process)

    scale = activation_post_process.calculate_qparams().to(
        _quantized_dtype(model, node)
    )

    orig_fq_users = list(node.users.keys())
    input_node = node.args[0]
    if _is_weight(model, input_node):
        # Quantize the weight once and remove the fq module, as
        # ``_plan_weights`` decided; a "baked" weight was quantized in
        # place through another fake-quant already.
        param = fetch_attr(model, input_node.target)
        action = model.meta.get("weight_plan", {}).get(
            input_node.target, "bake"
        )
        if action == "bake":
            param.data = torch.ops.quantized_ops.quantize(
                param.data, scale, qmap=activation_post_process.qmap
            )
        elif action == "copy":
            weight = torch.ops.quantized_ops.quantize(
                param.data, scale, qmap=activation_post_process.qmap
            )
            # A bias in a dtype of PyTorch is only divided by its scale.
            suffix = activation_post_process.dtype or "scaled"
            with graph.inserting_before(node):
                copied = create_getattr_from_value(
                    model, graph, f"{input_node.name}_{suffix}", weight
                )
            _own_baked(copied, input_node, activation_post_process, "codes")
            input_node = copied
        node.replace_all_uses_with(input_node)
        quantized = input_node

        # Annotate weight dtype
        input_node.meta["dtype"] = activation_post_process.dtype
    else:
        # Replace fake quant module with a quantize node
        with graph.inserting_before(node):
            qparam_node = create_getattr_from_value(
                model, graph, next(iter(node.users)).name + "_scale", scale
            )
            # TODO quantization map can be shared among multiple quantize nodes?
            get_attr_node = (
                None
                if activation_post_process.qmap is None
                else create_getattr_from_value(
                    model, graph, "qmap", activation_post_process.qmap
                )
            )
            quantized_node = graph.call_function(
                torch.ops.quantized_ops.quantize.default,
                (node.args[0], qparam_node, None, None, None, get_attr_node),
            )

        # Annotate input dtype
        quantized_node.meta["dtype"] = activation_post_process.dtype

        node.replace_all_uses_with(quantized_node)
        quantized = quantized_node
    if input_node.op == "get_attr":
        # A per-channel scale is a column for the quantize but a row for
        # the GEMM's dequantize; that of a mixture's experts is a row already.
        if scale.ndim == 4:
            scale = scale.view(-1, 1, 1)
        elif scale.ndim == 2 or scale.shape[-1:] == (scale.numel(),):
            scale = scale.view(-1)
    graph.erase_node(node)

    # A bias, and a cast with no scale, get no dequantize node.
    if isinstance(
        activation_post_process,
        (_DerivedObserverOrFakeQuantize, DirectCastFakeQuantize),
    ):
        return

    for user_node in orig_fq_users:
        if is_gemm_op(user_node) or is_grouped_mm(user_node):
            user_node.meta["dtype"] = output_dtype
            # A GEMM reading the value at both operands (``x @ x``) takes
            # its scale once per operand.
            reads = sum(arg is quantized for arg in user_node.args[:2])
            if reads > 1 and scale.numel() > 1:
                raise NotImplementedError(
                    f"{user_node.name} reads {quantized.name} at both "
                    "operands under a scale per channel"
                )
            product = scale**reads

            # Insert dequantize node before the node that appear the earlist in
            # the graph
            node_index_map = {n: i for i, n in enumerate(graph.nodes)}
            all_user_nodes = sorted(
                user_node.users.keys(),
                key=lambda n: node_index_map.get(n, float("inf")),
            )
            maybe_dq_node = all_user_nodes[0]

            if (
                maybe_dq_node.op != "call_function"
                or maybe_dq_node.target
                != torch.ops.quantized_ops.dequantize.default
            ):
                # Insert a dequantize node after the gemm operation, reading
                # the GEMM's result through the table of its dtype.
                quant_map = _result_table(
                    user_node, output_dtype, float_accumulation, device
                )
                with graph.inserting_before(maybe_dq_node):
                    qparam_node = create_getattr_from_value(
                        model, graph, user_node.name + "_scale", product
                    )
                    arguments = (user_node, qparam_node)
                    if quant_map is not None:
                        get_attr_node = create_getattr_from_value(
                            model, graph, "qmap", quant_map
                        )
                        arguments += (None, None, None, get_attr_node)
                    dequantized_node = graph.call_function(
                        torch.ops.quantized_ops.dequantize.default, arguments
                    )
                    # The next fake-quant reads its input's float dtype
                    # here: the dequantized result has the GEMM's.
                    dequantized_node.meta["val"] = user_node.meta["val"]

                # We need to save orig users before updating users because
                # the list of users will change as we update users
                orig_users = list(user_node.users.keys())
                for user in orig_users:
                    if id(user) == id(dequantized_node):
                        continue
                    user.replace_input_with(user_node, dequantized_node)
            else:
                # Update the scale if a dequantize node already exists
                qparam_node = maybe_dq_node.args[1]
                buffer = model.get_buffer(qparam_node.target)
                model.register_buffer(qparam_node.target, product * buffer)
        else:
            # Insert a dequantize node after the quantize node
            with graph.inserting_before(quantized_node.next):
                qparam_node = create_getattr_from_value(
                    model, graph, user_node.name + "_scale", scale
                )
                dequantized_node = graph.call_function(
                    torch.ops.quantized_ops.dequantize.default,
                    (quantized_node, qparam_node),
                )

            user_node.replace_input_with(quantized_node, dequantized_node)


def _result_table(
    gemm: Node,
    output_dtype: Optional[str],
    float_accumulation: Optional[torch.dtype],
    device,
):
    """The table the dequantize after quantized GEMM ``gemm`` reads the
    GEMM's result through: an integer accumulation's (``output_dtype``);
    else, for a bfloat16 result (``matrix_result_dtype``), the bfloat16
    identity table; else none, the result keeping its own float."""
    if output_dtype is not None:
        return parse_dtype(output_dtype).quantization_map(device)
    result = matrix_result_dtype(gemm.meta["val"].dtype, float_accumulation)
    if result == torch.bfloat16:
        return bfloat16_values(device)
    return None


# The 16-bit floats a float32 accumulation widens a GEMM's result from.
_WIDENED_FLOATS = (torch.bfloat16, torch.float16)
# Each aten GEMM's ``quantized_ops`` twin: the same product, in the aten
# op's layout by default, that also takes an ``out_dtype``.
_OUT_DTYPE_TWINS = {
    torch.ops.aten.conv2d.default: torch.ops.quantized_ops.conv2d.default,
    torch.ops.aten.linear.default: torch.ops.quantized_ops.linear.default,
    torch.ops.aten.matmul.default: torch.ops.quantized_ops.matmul.default,
    _GROUPED_MM: torch.ops.quantized_ops.grouped_mm.default,
}
# The quantizes whose codes a GEMM reads, each giving its codes in the float
# dtype of its input.
_CODE_QUANTIZES = (
    torch.ops.quantized_ops.quantize.default,
    torch.ops.quantized_ops.quantize_mx.default,
)


def matrix_result_dtype(
    input_dtype: torch.dtype, accumulation: Optional[torch.dtype]
) -> torch.dtype:
    """The dtype a matrix-unit GEMM on ``input_dtype`` values gives under
    float ``accumulation`` (None for none): float32 for a 16-bit float
    under a float32 accumulation, else the input's own dtype."""
    if accumulation == torch.float32 and input_dtype in _WIDENED_FLOATS:
        return torch.float32
    return input_dtype


def type_gemm_results(
    model: GraphModule,
    accumulation: Optional[torch.dtype],
    model_dtype: Optional[torch.dtype],
    example_inputs: Optional[Sequence[Any]] = None,
) -> None:
    """Type the result of each matrix-unit GEMM of ``model`` and of its
    submodules in ``matrix_result_dtype``, as the matrix unit outputs it,
    and let the ops after it compute in what they read.

    A matrix-unit GEMM reads the matrix unit's inputs: quantized operands,
    or floats in ``model_dtype``, to which it casts down the operands that
    a GEMM ahead of it widened.  A GEMM the model wrote on other floats, which
    the host runs, and an unquantized GEMV, which the vector unit runs in its
    own dtype, keep the dtype of the op the model wrote, as does a GEMM typed
    with an integer accumulation (its ``meta["dtype"]``).  A retyped GEMM
    computes as its form that takes an ``out_dtype`` (``_OUT_DTYPE_TWINS``,
    or its own for a ``quantized_ops`` GEMM).  The ops after it compute in
    what they read, by PyTorch's type promotion, but for an op PyTorch runs
    in one dtype only (``_refuses_mixed_floats``: ``_grouped_mm``, ``mm``,
    a ``linear``, an ``index_put`` into a bfloat16 buffer), whose operands
    are cast down, right before it, to the narrowest float among them, so
    the op computes as the model wrote it.

    Args:
        model: The graph module, rewritten in place.
        accumulation: The float the matrix unit accumulates in, or None.
        model_dtype: The model's dtype; None only when ``accumulation`` is
            not float32.
        example_inputs: The values of ``model``'s placeholders, in order,
            whose shapes the ops are computed on: a graph exported with a
            dynamic dimension records symbolic shapes, on which an op that
            reshapes by them cannot run.  None computes on the recorded
            values.

    Raises:
        ValueError: A float32 accumulation without ``model_dtype``.
    """
    # Only a float32 accumulation widens a GEMM's result.
    if accumulation != torch.float32:
        return
    if model_dtype is None:
        raise ValueError(
            "a float32 accumulation types the matrix-unit GEMMs, which read "
            "the model's dtype: pass model_dtype"
        )
    for module in model.modules():
        if isinstance(module, GraphModule):
            inputs = example_inputs if module is model else None
            _retype(module, model_dtype, inputs)
            module.recompile()


def _retype(
    module: GraphModule,
    model_dtype: torch.dtype,
    inputs: Optional[Sequence[Any]],
) -> None:
    """``type_gemm_results`` on the ops of ``module``, in order, each op's
    value recomputed from its operands' and its operands settled first
    (``_ValueWalk.settle_operands``); ``inputs`` are its placeholders'
    values, or None for the recorded ones."""
    walk = _ValueWalk(module, inputs)
    for node in walk.ops():
        is_gemm = is_gemm_op(node) or is_grouped_mm(node)
        # Its recorded value, if it has one, is still what the model computes.
        written = getattr(walk.value(node), "dtype", None)
        if (
            is_gemm
            and written == model_dtype
            and not _is_gemv(node, walk.value)
        ):
            floats = [
                operand
                for operand in node.args[:2]
                if not isinstance(operand.meta.get("dtype"), str)
            ]
            walk.cast_down(node, floats, model_dtype)
        walk.settle_operands(node)
        walk.compute(node)
        if node.meta.get("dtype") is not None or not is_gemm:
            continue
        result = walk.value(node).dtype
        dtype = matrix_result_dtype(result, torch.float32)
        if dtype != result and _on_matrix_inputs(node, model_dtype, walk.value):
            node.target = _OUT_DTYPE_TWINS.get(node.target, node.target)
            node.kwargs = {**node.kwargs, "out_dtype": dtype}
            walk.compute(node)


class _ValueWalk:
    """The ops of a graph module in order, each one's value recomputed from
    its operands' on fake tensors of one mode of its own, whatever mode the
    recorded values come from; a node that records a ``meta["val"]`` takes
    the new one.  A higher-order op keeps its recorded value.  Given
    ``inputs``, the placeholders take their shapes, so a size the graph
    reads at run time and the arithmetic on it are recomputed from them."""

    def __init__(self, module: GraphModule, inputs=None):
        self.module = module
        self.mode = FakeTensorMode(allow_non_fake_inputs=True)
        self.computed = {}
        placeholders = module.graph.find_nodes(op="placeholder")
        if inputs is not None and len(inputs) != len(placeholders):
            raise ValueError(
                f"{len(inputs)} inputs for a graph of {len(placeholders)} "
                "placeholders"
            )
        for placeholder, value in zip(placeholders, inputs or ()):
            if isinstance(value, torch.Tensor):
                with self.mode:
                    value = torch.empty_strided(
                        value.shape, value.stride(), dtype=value.dtype
                    )
            self.computed[placeholder] = value

    def ops(self) -> list:
        """The ops the walk recomputes: ATen and custom ops, the result
        picks and the scalar arithmetic on sizes (``operator``'s
        functions)."""
        return [
            node
            for node in list(self.module.graph.nodes)
            if node.op == "call_function"
            and (
                isinstance(node.target, torch._ops.OpOverload)
                or getattr(node.target, "__module__", None) == "_operator"
            )
        ]

    def value(self, node: Node):
        """``node``'s value as a fake tensor of the walk's mode: its
        recorded one's shape and dtype, or a weight's when none is
        recorded."""
        if node in self.computed:
            return self.computed[node]
        value = node.meta.get("val")
        if node.op == "get_attr" and value is None:
            value = fetch_attr(self.module, node.target)
        if not isinstance(value, torch.Tensor):
            return value
        if getattr(value, "fake_mode", None) is self.mode:
            return value
        with self.mode:
            return torch.empty_strided(
                value.shape, value.stride(), dtype=value.dtype
            )

    def compute(self, node: Node) -> None:
        """Record ``node``'s value, computed from its operands'; an op whose
        result's shape depends on its operands' values (a boolean-mask
        ``index``) is sized from the constants it depends on, as
        ``ShapeProp`` sizes it."""
        args, kwargs = map_arg((node.args, node.kwargs), self.value)
        try:
            with self.mode:
                self.computed[node] = node.target(*args, **kwargs)
        except VALUE_DEPENDENT_SHAPE:
            operands = {n.name: self.value(n) for n in node.all_input_nodes}
            sized = ShapeProp(self.module).sized_by_constants(node, operands)
            with self.mode:
                self.computed[node] = torch.empty_strided(
                    sized.shape, sized.stride(), dtype=sized.dtype
                )
        if "val" in node.meta:
            node.meta["val"] = self.computed[node]

    def settle_operands(self, node: Node) -> None:
        """Cast down, right before ``node``, each operand in a float wider
        than another's when PyTorch refuses ``node`` on their mix.  An
        operand holding codes (a quantized ``meta["dtype"]``) is narrowed
        where they are made instead (``narrow_codes``), so ``node`` reads
        the codes themselves.  A ``_grouped_mm`` in float32, which PyTorch
        refuses too, becomes the form of it that takes any float."""
        floats = [
            n
            for n in node.all_input_nodes
            if isinstance(self.value(n), torch.Tensor)
            and self.value(n).is_floating_point()
        ]
        dtypes = {self.value(n).dtype for n in floats}
        if node.target is _GROUPED_MM and dtypes == {torch.float32}:
            node.target = _GROUPED_MM_FP32
        args, kwargs = map_arg((node.args, node.kwargs), self.value)
        if len(dtypes) < 2 or not _refuses_mixed_floats(
            node.target, args, kwargs
        ):
            return
        self.cast_down(
            node, floats, min(dtypes, key=lambda dtype: dtype.itemsize)
        )

    def cast_down(
        self, node: Node, operands: Sequence[Node], narrow: torch.dtype
    ) -> None:
        """Have ``node`` read those of its ``operands`` that are in another
        float than ``narrow`` through a cast to it, and codes as
        ``narrow_codes`` makes them."""
        graph = self.module.graph
        for operand in operands:
            if self.value(operand).dtype == narrow:
                continue
            if isinstance(operand.meta.get("dtype"), str):
                self.narrow_codes(operand, narrow)
                continue
            with graph.inserting_before(node):
                cast = graph.call_function(
                    torch.ops.aten._to_copy.default,
                    (operand,),
                    {"dtype": narrow},
                )
            with self.mode:
                cast.meta["val"] = self.value(operand).to(narrow)
            node.replace_input_with(operand, cast)

    def narrow_codes(self, codes: Node, narrow: torch.dtype) -> None:
        """Have the quantize making ``codes`` quantize its input cast down to
        ``narrow``, the float the model computes that value in, so its codes
        come in ``narrow``; the ops the walk computed on them are settled
        (``settle_operands``) and computed again.

        Raises:
            NotImplementedError: No quantize makes ``codes`` through
                views (a constant stored quantized).
        """
        # Back through the result pick and the views of the codes, which
        # keep their quantized dtype, to the quantize.
        quantize = codes
        while quantize.target not in _CODE_QUANTIZES:
            source = quantize.args[0] if quantize.args else None
            if not isinstance(source, Node) or (
                quantize.target is not operator.getitem
                and source.meta.get("dtype") != codes.meta["dtype"]
            ):
                raise NotImplementedError(
                    f"{codes.name} holds {codes.meta['dtype']} codes in a "
                    f"float wider than {narrow}, and no quantize makes them "
                    "through views: narrowing them is not built"
                )
            quantize = source
        source = quantize.args[0]
        with self.module.graph.inserting_before(quantize):
            cast = self.module.graph.call_function(
                torch.ops.aten._to_copy.default, (source,), {"dtype": narrow}
            )
        with self.mode:
            cast.meta["val"] = self.value(source).to(narrow)
        quantize.replace_input_with(source, cast)
        changed = {cast}
        for op in self.ops():
            if op in self.computed and changed.intersection(op.all_input_nodes):
                self.settle_operands(op)
                self.compute(op)
                changed.add(op)


def _refuses_mixed_floats(target, args, kwargs) -> bool:
    """Does PyTorch refuse ``target`` on operands of these shapes and dtypes
    (``args`` and ``kwargs`` hold fake tensors)?  Run on zero-filled real
    tensors, since a fake tensor's kernel checks no dtypes."""

    def real(v):
        if isinstance(v, torch.Tensor):
            return torch.zeros(v.shape, dtype=v.dtype)
        return v

    try:
        target(*tree_map(real, args), **tree_map(real, kwargs))
    except RuntimeError:
        return True
    return False


def _on_matrix_inputs(gemm: Node, model_dtype: torch.dtype, value) -> bool:
    """Does ``gemm`` run on a matrix unit: does it read quantized operands
    or floats in ``model_dtype``, and is it no unquantized GEMV (one
    activation row)?  ``value`` gives a node's value."""
    operands = gemm.args[:2]
    quantized = [isinstance(n.meta.get("dtype"), str) for n in operands]
    if not all(
        q or value(n).dtype == model_dtype for q, n in zip(quantized, operands)
    ):
        return False
    return any(quantized) or not _is_gemv(gemm, value)


def _is_gemv(gemm: Node, value) -> bool:
    """Has ``gemm`` one activation row?  ``value`` gives a node's value."""
    if is_conv2d(gemm):
        return False
    activation, other = (value(n).shape for n in gemm.args[:2])
    # A batched matmul steps its batch dims one element at a time.
    if is_matmul(gemm) and max(len(activation), len(other)) > 2:
        return activation[-2] == 1
    return math.prod(activation[:-1]) == 1


MX_OP_MAPPING = {
    torch.ops.aten.conv2d.default: torch.ops.quantized_ops.conv2d_mx.default,
    torch.ops.aten.linear.default: torch.ops.quantized_ops.linear_mx.default,
    torch.ops.aten.matmul.default: torch.ops.quantized_ops.matmul_mx.default,
    _GROUPED_MM: torch.ops.quantized_ops.grouped_mm_mx.default,
    _GROUPED_MM_FP32: torch.ops.quantized_ops.grouped_mm_mx.default,
    _SDPA: torch.ops.quantized_ops.sdpa_mx.default,
}

# An attention operand's scale kwarg, by its position among the operands.
_ATTENTION_SCALES = ("query_scale", "key_scale", "value_scale")
# The same of ``sdpa_backward``, which reads no scale of the value that the
# attention reads, and the place of the gradient along its features.
_SDPA_BACKWARD = torch.ops.quantized_ops.sdpa_backward.default
_BACKWARD_SCALES = {
    0: "query_scale",
    1: "key_scale",
    10: "query_by_rows_scale",
    11: "key_by_keys_scale",
    12: "value_by_features_scale",
    13: "grad_by_features_scale",
    14: "grad_by_rows_scale",
}
_GRADIENT_BY_FEATURES = 13

# The GEMMs whose operands may carry a global scale: they apply it to their
# product, as ``alpha``.
_GEMMS = (
    torch.ops.aten.linear.default,
    torch.ops.aten.matmul.default,
    _GROUPED_MM,
    _GROUPED_MM_FP32,
    torch.ops.quantized_ops.linear_mx.default,
    torch.ops.quantized_ops.matmul_mx.default,
    torch.ops.quantized_ops.grouped_mm_mx.default,
)


def _quantization(module: FakeQuantizeBase) -> str:
    """How fake-quant ``module`` quantizes what it reads: its class, dtype
    and settings, which fix the tensors convert stores for a weight.  A bias
    has its scale from its GEMM's input too, so that is named."""
    settings = module.extra_repr()
    if isinstance(module, _DerivedObserverOrFakeQuantize):
        settings = f"scale={module.calculate_qparams().tolist()}"
    return f"{type(module).__qualname__}({module.dtype}, {settings})"


def _own_baked(
    node: Node, weight: Node, module: FakeQuantizeBase, role: str
) -> None:
    """Record on ``node``, a tensor convert stores for ``weight`` through
    fake-quant ``module``, its owner name (``meta[OWNER]``): the weight's,
    the quantization (``_quantization``) and the tensor's ``role`` in it
    (its codes, scale, zero point...).  Every program of a set that stores
    that tensor names it alike, so the set stores it once.  A weight with
    no recorded owner leaves ``node`` with none."""
    owner = weight.meta.get(OWNER)
    if owner is not None:
        node.meta[OWNER] = f"{owner}:{_quantization(module)}:{role}"


def _weight_buffers(
    model: GraphModule,
    input_node: Node,
    module: FakeQuantizeBase,
    quantize: Callable[[], Tuple[torch.Tensor, ...]],
) -> Tuple[Tuple[torch.Tensor, ...], bool]:
    """The tensors a block-quantized weight is stored as, ``quantize()``.

    A weight ``_plan_weights`` shared (``"bake"`` / ``"baked"``) is stored
    once for every graph converted with it: the first graph to convert it
    keeps its tensors in ``meta["weight_buffers"]``, keyed by the
    parameter's memory and ``module``'s spec, and every later one reads
    those very tensors.  Any other weight gets this graph's own.

    Args:
        model: The graph being converted.
        input_node: The weight's ``get_attr``.
        module: The fake-quant reading it.
        quantize: Computes the stored tensors from the weight.

    Returns:
        ``(tensors, shared)``: the tensors, and whether other graphs hold
        them too, so they must be registered as they are, not copied.

    Raises:
        RuntimeError: This graph's fake-quant now gives the weight another
            value than it gave the graph that stored it.
    """
    action = model.meta.get("weight_plan", {}).get(input_node.target, "bake")
    stored = model.meta.get("weight_buffers")
    if stored is None or action not in ("bake", "baked"):
        return quantize(), False
    param = fetch_attr(model, input_node.target)
    key = (param.data_ptr(), tuple(param.shape), _quantization(module))
    value = _weight_values(param, [module])[0]
    if key not in stored:
        stored[key] = (quantize(), value)
    tensors, first = stored[key]
    if not torch.equal(value, first):
        raise RuntimeError(
            f"{input_node.target} dequantizes differently here than in the "
            "graph that stored it: a shared fake-quant changed in between"
        )
    return tensors, True


def replace_observer_with_quantize_mx_node_decomposed(
    model: torch.fx.GraphModule,
    node: Node,
    modules: Dict[str, torch.nn.Module],
    seed: Optional[Node] = None,
):
    """Replace a microscaling fake-quant with a ``quantize_mx`` and the ops
    reading it with their ``_mx`` twins.

    Args:
        model: Graph rewritten in place.
        node: The fake-quant's ``call_module``.
        modules: ``model``'s modules by name.
        seed: int64 scalar an activation's ``quantize_mx`` rounds
            stochastically under, or None to round to the nearest value.

    Returns:
        ``(quantized, scale, code, global_scale)``: the nodes holding the
        quantized values, their block scales, the codebook they index (or
        None) and the global scale (or None).
    """
    graph = model.graph
    assert modules is not None
    assert isinstance(node.target, str)
    activation_post_process = modules[node.target]
    assert_and_get_unique_device(activation_post_process)

    input_node = node.args[0]
    is_weight = _is_weight(model, input_node)
    input_dtype = activation_post_process.dtype
    node_to_quantize = input_node
    # A fake-quant shared by several graphs is converted once per graph, so
    # the converted table and dtype stay local rather than overwrite it.
    qmap, dtype = activation_post_process.qmap, input_dtype

    if isinstance(activation_post_process.ch_axis, int):
        activation_post_process.ch_axis = (activation_post_process.ch_axis,)

    if activation_post_process.outlier_threshold is not None:
        # The stream takes the observed maximum plus one percentage point,
        # rounded to the nearest whole percent: headroom for the blocks
        # above the mean.
        observed = activation_post_process.max_outlier_pct.item()
        stream_pct = round((observed + 0.01) * 100) / 100
        # ``CSR_STREAM_PCT`` declares the stream at that rate instead (never
        # below what was observed).
        if os.environ.get("CSR_STREAM_PCT"):
            stream_pct = max(observed, float(os.environ["CSR_STREAM_PCT"]))
        logger.info(
            f"{node.target}: {observed:.4%} outliers observed, stream "
            f"declared at {stream_pct:.4%}"
        )

    dequant_code, quant_code = None, None
    if activation_post_process.is_codebook_quantization:
        table = qmap
        # A codebook is already the levels, one row per attention head; a
        # lookup table holds them once per bfloat16 bit pattern.
        per_head = table.dim() > 1
        values = table if per_head else torch.unique(table)

        dtype = stored_dtype_name(activation_post_process.dtype)
        # A lookup table answers with the index directly, since it is
        # indexed by the value itself.  A codebook stays the levels, and
        # the midpoints it is compared against travel beside it as the
        # quantize's ``output_code``, which is what turns a value into an
        # index there.
        qmap = (
            values
            if per_head
            else torch.searchsorted(values, table).to(torch.int64)
        )
        # Entries without a dtype of their own are stored in the dtype of
        # the tensor they stand for.  The midpoints are taken from the
        # levels as fitted.
        entries = values
        if activation_post_process.code_dtype is None:
            entries = values.to(_quantized_dtype(model, node))

        with graph.inserting_before(node):
            dequant_code = create_getattr_from_value(
                model, graph, "code", entries
            )
            if not is_weight:
                midpoints = (values[..., :-1] + values[..., 1:]) / 2
                quant_code = create_getattr_from_value(
                    model, graph, "code", midpoints
                )

        if activation_post_process.code_dtype is not None:
            dequant_code.meta["dtype"] = activation_post_process.code_dtype
        if is_weight:
            _own_baked(
                dequant_code, input_node, activation_post_process, "code"
            )

    uses_global_scale = activation_post_process.global_scale
    filters_outliers = activation_post_process.outlier_threshold is not None
    if uses_global_scale and filters_outliers:
        raise NotImplementedError(
            "A global scale with outlier filtering has no lowering yet"
        )
    if seed is not None and filters_outliers:
        raise NotImplementedError(
            "Stochastic rounding with outlier filtering has no lowering yet"
        )

    get_attr_node = scale_qmap = global_scale_node = None
    if is_weight:
        # quantize model parameter and remove the fq module
        param = fetch_attr(model, input_node.target)

        def quantize():
            global_scale = (
                calculate_global_scale(
                    param.data,
                    activation_post_process.quant_max,
                    activation_post_process.scale_max,
                )
                if uses_global_scale
                else None
            )
            scale, weight = torch.ops.quantized_ops.quantize_mx(
                param.data,
                qmap,
                activation_post_process.ch_axis,
                activation_post_process.block_size,
                activation_post_process.quant_max,
                activation_post_process.power_2_scale,
                activation_post_process.scale_qmap,
                global_scale=global_scale,
            )
            return weight, scale, global_scale

        (weight, scale, global_scale), shared = _weight_buffers(
            model, input_node, activation_post_process, quantize
        )
        with graph.inserting_before(node):
            quantized_node = create_getattr_from_value(
                model,
                graph,
                input_node.name + "_" + input_dtype,
                weight,
                copy=not shared,
            )
            scale_node = create_getattr_from_value(
                model,
                graph,
                input_node.name + "_scale",
                scale,
                copy=not shared,
            )
            if global_scale is not None:
                global_scale_node = create_getattr_from_value(
                    model,
                    graph,
                    input_node.name + "_global_scale",
                    global_scale,
                    copy=not shared,
                )
        for stored, role in (
            (quantized_node, "codes"),
            (scale_node, "scale"),
            (global_scale_node, "global_scale"),
        ):
            if stored is not None:
                _own_baked(stored, input_node, activation_post_process, role)
    else:
        with graph.inserting_before(node):
            get_attr_node = create_getattr_from_value(
                model, graph, "qmap", qmap
            )

            scale_qmap = None
            if activation_post_process.scale_qmap is not None:
                scale_qmap = create_getattr_from_value(
                    model, graph, "qmap", activation_post_process.scale_qmap
                )

            target = torch.ops.quantized_ops.quantize_mx.default
            args = [
                node_to_quantize,
                get_attr_node,
                activation_post_process.ch_axis,
                activation_post_process.block_size,
                activation_post_process.quant_max,
                activation_post_process.power_2_scale,
                scale_qmap,
                quant_code,
            ]

            if uses_global_scale:
                # ``calculate_global_scale`` as graph nodes: the amax over
                # the whole tensor, then scalar arithmetic.
                magnitude = graph.call_function(
                    torch.ops.aten.abs.default, (node_to_quantize,)
                )
                amax = graph.call_function(
                    torch.ops.aten.amax.default, (magnitude,)
                )
                ratio = graph.call_function(
                    torch.ops.aten.div.Scalar,
                    (
                        amax,
                        activation_post_process.quant_max
                        * activation_post_process.scale_max,
                    ),
                )
                global_scale_node = graph.call_function(
                    torch.ops.aten.clamp_min.default,
                    (ratio, torch.finfo(torch.float32).tiny),
                )

            if seed is not None or uses_global_scale:
                args += [seed, global_scale_node]

            if activation_post_process.outlier_threshold is not None:
                target = torch.ops.quantized_ops.quantize_mx_outlier.default
                args.extend(
                    [
                        float(activation_post_process.outlier_threshold),
                        stream_pct,
                    ]
                )
                num_outputs = 5
            else:
                num_outputs = 2

            quantize_mx_node = graph.call_function(target, tuple(args))

            output_nodes = [
                graph.call_function(operator.getitem, (quantize_mx_node, i))
                for i in range(num_outputs)
            ]

        scale_dtype = (
            "fp8_e8m0"
            if activation_post_process.power_2_scale
            else activation_post_process.scale_dtype
        )

        if num_outputs == 5:
            csr_data_node = output_nodes[0]
            csr_indices_node = output_nodes[1]
            csr_indptr_node = output_nodes[2]
            scale_node = output_nodes[3]
            quantized_node = output_nodes[4]
            dtype_tuple = (
                None,
                None,
                None,
                scale_dtype,
                dtype,
            )
            quantize_mx_node.meta["outlier_rate"] = observed
        else:
            scale_node, quantized_node = output_nodes
            dtype_tuple = (scale_dtype, dtype)

        quantize_mx_node.meta["dtype"] = dtype_tuple

    quantized_node.meta["dtype"] = dtype

    if activation_post_process.power_2_scale:
        scale_node.meta["dtype"] = "fp8_e8m0"
    elif activation_post_process.scale_dtype is not None:
        scale_node.meta["dtype"] = activation_post_process.scale_dtype

    orig_fq_users = list(node.users.keys())

    node.replace_all_uses_with(quantized_node)
    graph.erase_node(node)

    if len(input_node.users) == 0:
        graph.erase_node(input_node)

    for user in orig_fq_users:
        # Keep the original nodes for other users
        kwarg1, kwarg2 = dequant_code, scale_node
        global_scale_arg = global_scale_node
        operand = quantized_node

        # Skip device alignment node
        if user.target == torch.Tensor.to:
            user_device = user.args[1]
            with graph.inserting_before(user):
                if kwarg1 is not None:
                    kwarg1 = graph.call_function(
                        torch.Tensor.to, (dequant_code, user_device)
                    )
                kwarg2 = graph.call_function(
                    torch.Tensor.to, (scale_node, user_device)
                )
                if global_scale_arg is not None:
                    global_scale_arg = graph.call_function(
                        torch.Tensor.to, (global_scale_node, user_device)
                    )
            operand = user
            user = next(iter(user.users))

        kwargs = OrderedDict(user.kwargs)
        kwargs.setdefault("block_size", activation_post_process.block_size)
        if user.target in (_SDPA, MX_OP_MAPPING[_SDPA]):
            # The query, key and value each carry their own scale; the
            # query and the probabilities share a codebook, the key and the
            # value the other.  The probabilities are quantized inside the
            # attention kernel with the query's parameters.
            positions = [i for i, a in enumerate(user.args) if a is operand]
            for position in positions:
                kwargs.setdefault(_ATTENTION_SCALES[position], kwarg2)
            if 0 in positions:
                if get_attr_node is None:
                    # A parameter was quantized here and now; the
                    # probabilities still are in the kernel.
                    with graph.inserting_before(user):
                        get_attr_node = create_getattr_from_value(
                            model, graph, "qmap", qmap
                        )
                kwargs.setdefault("input_code", kwarg1)
                kwargs.setdefault("probs_qmap", get_attr_node)
                kwargs.setdefault(
                    "probs_quant_max", activation_post_process.quant_max
                )
                kwargs.setdefault("probs_scale_qmap", scale_qmap)
                kwargs.setdefault("probs_code", quant_code)
                kwargs.setdefault(
                    "force_scale_power_of_two",
                    activation_post_process.power_2_scale,
                )
            if positions != [0]:
                kwargs.setdefault("weight_code", kwarg1)
        elif user.target is _SDPA_BACKWARD:
            # Each operand of codes carries its own scale.  What the backward
            # quantizes itself takes the parameters of the query, for the
            # probabilities, and of the gradient.
            positions = [i for i, a in enumerate(user.args) if a is operand]
            for position in positions:
                if position in _BACKWARD_SCALES:
                    kwargs.setdefault(_BACKWARD_SCALES[position], kwarg2)
            if get_attr_node is None:
                with graph.inserting_before(user):
                    get_attr_node = create_getattr_from_value(
                        model, graph, "qmap", qmap
                    )
            kwargs.setdefault(
                "force_scale_power_of_two",
                activation_post_process.power_2_scale,
            )
            if 0 in positions:
                kwargs.setdefault("input_code", kwarg1)
                kwargs.setdefault("probs_qmap", get_attr_node)
                kwargs.setdefault(
                    "probs_quant_max", activation_post_process.quant_max
                )
                kwargs.setdefault("probs_scale_qmap", scale_qmap)
                kwargs.setdefault("probs_code", quant_code)
            if _GRADIENT_BY_FEATURES in positions:
                kwargs.setdefault("grad_code", kwarg1)
                kwargs.setdefault("error_qmap", get_attr_node)
                kwargs.setdefault(
                    "error_quant_max", activation_post_process.quant_max
                )
                kwargs.setdefault("error_scale_qmap", scale_qmap)
                kwargs.setdefault("error_code", quant_code)
        else:
            if user.args[0] is operand:
                kwargs.setdefault("input_code", kwarg1)
                kwargs.setdefault("input_scale", kwarg2)
            if user.args[1] is operand:
                kwargs.setdefault("weight_code", kwarg1)
                kwargs.setdefault("weight_scale", kwarg2)

        if global_scale_arg is not None:
            if user.target not in _GEMMS:
                raise NotImplementedError(
                    f"A global scale on {user.target} has no lowering yet"
                )
            # ``alpha`` collects the operands' global scales, one multiply
            # per operand after the first.
            alpha = kwargs.get("alpha")
            if alpha is not None:
                with graph.inserting_before(user):
                    global_scale_arg = graph.call_function(
                        torch.ops.aten.mul.Tensor, (alpha, global_scale_arg)
                    )
            kwargs["alpha"] = global_scale_arg

        order = [
            "input_scale",
            "weight_scale",
            "query_scale",
            "key_scale",
            "value_scale",
            "block_size",
            "input_code",
            "weight_code",
            "alpha",
            "probs_qmap",
            "probs_quant_max",
            "probs_scale_qmap",
            "probs_code",
            "force_scale_power_of_two",
            "A_data",
            "A_indices",
            "A_indptr",
        ]
        kwargs = OrderedDict(
            [(key, kwargs[key]) for key in order if key in kwargs]
            + [(key, val) for key, val in kwargs.items() if key not in order]
        )

        # Replace the node with its MX counterpart
        if user.target in MX_OP_MAPPING:
            with graph.inserting_before(user):
                mx_op_node = graph.call_function(
                    MX_OP_MAPPING[user.target], user.args, kwargs
                )

            user.replace_all_uses_with(mx_op_node)
            graph.erase_node(user)

            mx_op_node.meta = user.meta
        elif user.target in (*MX_OP_MAPPING.values(), _SDPA_BACKWARD):
            mx_op_node = user
            mx_op_node.kwargs = kwargs
        elif user.target == torch.ops.quantized_ops.spmm_csr.default:
            assert (
                input_node.op == "get_attr"
            ), f"Expect input node to be a get_attr, but found {input_node.op}"
            user.args = user.args[:-1] + (quantized_node,)
            user.kwargs = {
                "B_scale": kwargs.get("weight_scale"),
                "B_code": kwargs.get("weight_code"),
                "block_size": activation_post_process.block_size,
            }
        else:
            raise RuntimeError(
                f"Unsupported user node {user.target} for quantization, "
                f"expected one of {list(MX_OP_MAPPING.keys())}"
            )

        if (
            activation_post_process.outlier_threshold is not None
            and input_node.op != "get_attr"
        ):
            # For now only support linear layers
            assert mx_op_node.target in [
                torch.ops.aten.linear.default,
                torch.ops.aten.matmul.default,
                torch.ops.quantized_ops.linear_mx.default,
                torch.ops.quantized_ops.matmul_mx.default,
            ], (
                "Only GEMM is supported for outlier suppresion, got "
                f"{user.target}"
            )

            weight_node = mx_op_node.args[1]

            if mx_op_node.target in [
                torch.ops.quantized_ops.linear_mx.default,
                torch.ops.quantized_ops.matmul_mx.default,
            ]:
                mx_op_node.kwargs = {
                    **mx_op_node.kwargs,
                    "A_data": csr_data_node,
                    "A_indices": csr_indices_node,
                    "A_indptr": csr_indptr_node,
                }
                mx_op_node.meta["outlier_rate"] = observed
            else:
                with graph.inserting_before(mx_op_node):
                    spmm_node = graph.call_function(
                        torch.ops.quantized_ops.spmm_csr.default,
                        (
                            csr_data_node,
                            csr_indices_node,
                            csr_indptr_node,
                            weight_node,
                        ),
                        {
                            "B_scale": kwargs.get("weight_scale"),
                            "B_code": kwargs.get("weight_code"),
                            "block_size": activation_post_process.block_size,
                        },
                    )

                with graph.inserting_after(mx_op_node):
                    add_node = graph.call_function(
                        torch.ops.aten.add.Tensor, (spmm_node, mx_op_node)
                    )

                mx_op_node.replace_all_uses_with(add_node)
                add_node.replace_input_with(add_node, mx_op_node)

    return quantized_node, scale_node, dequant_code, global_scale_node


def _quantized_dtype(model: GraphModule, node: Node) -> torch.dtype:
    """The dtype of the tensor fake-quant ``node`` quantizes: a weight's,
    or the value its input op computes.  A scale and a codebook are kept
    in it.

    Raises:
        ValueError: The input holds no float tensor.
    """
    source = node.args[0]
    if source.op == "get_attr":
        value = fetch_attr(model, source.target)
    else:
        value = source.meta.get("val")
    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
        raise ValueError(
            f"{node.name}: quantizes {source.name}, which holds no float "
            "tensor to keep its scale in"
        )
    return value.dtype


def _is_weight(model: GraphModule, node: Node) -> bool:
    """Whether ``node`` reads a tensor that is quantized once, at convert: a
    ``get_attr`` the graph never writes in place (``written_buffers``: a
    KV cache, a state ``copy_``, which change at run time and so are
    quantized in the graph) and that ``_plan_weights`` did not leave to run
    time."""
    return (
        node.op == "get_attr"
        and node.target not in written_buffers(model.graph)
        and model.meta.get("weight_plan", {}).get(node.target) != "dynamic"
    )


def _replace_observer_with_groupwise_affine_q_dq_node_decomposed(
    model: torch.fx.GraphModule, node: Node, modules: Dict[str, torch.nn.Module]
):
    graph = model.graph
    assert modules is not None
    assert isinstance(node.target, str)
    activation_post_process = modules[node.target]
    assert_and_get_unique_device(activation_post_process)

    if isinstance(activation_post_process.ch_axis, int):
        activation_post_process.ch_axis = (activation_post_process.ch_axis,)

    input_node = node.args[0]

    if _is_weight(model, input_node):
        param = fetch_attr(model, input_node.target)

        def quantize():
            _, scale, zero_point = ops.group_wise_affine_fake_quant(
                param.data,
                list(activation_post_process.ch_axis),
                activation_post_process.block_size,
                activation_post_process.quant_min,
                activation_post_process.quant_max,
                activation_post_process.scale_qmap,
            )
            scale = scale.to(param.data.dtype)
            zero_point = zero_point.to(param.data.dtype)
            weight = torch.ops.quantized_ops.quantize(
                param.data,
                scale,
                zero_point,
                activation_post_process.ch_axis,
                activation_post_process.block_size,
                activation_post_process.qmap,
            )
            return weight, scale, zero_point

        (weight, scale, zero_point), shared = _weight_buffers(
            model, input_node, activation_post_process, quantize
        )
        with graph.inserting_before(node):
            quantized_node = create_getattr_from_value(
                model,
                graph,
                input_node.name + "_" + activation_post_process.dtype,
                weight,
                copy=not shared,
            )
            scale_node = create_getattr_from_value(
                model,
                graph,
                input_node.name + "_scale",
                scale,
                copy=not shared,
            )
            zero_point_node = create_getattr_from_value(
                model,
                graph,
                input_node.name + "_zero_point",
                zero_point,
                copy=not shared,
            )
        for stored, role in (
            (quantized_node, "codes"),
            (scale_node, "scale"),
            (zero_point_node, "zero_point"),
        ):
            _own_baked(stored, input_node, activation_post_process, role)
    else:
        # An activation's blocks change every step, so the qparams are
        # computed in the graph and come out of the quantize beside the value.
        with graph.inserting_before(node):
            qmap_node = create_getattr_from_value(
                model, graph, "qmap", activation_post_process.qmap
            )
            scale_qmap_node = None
            if activation_post_process.scale_qmap is not None:
                scale_qmap_node = create_getattr_from_value(
                    model, graph, "qmap", activation_post_process.scale_qmap
                )
            quantize_node = graph.call_function(
                torch.ops.quantized_ops.quantize_affine.default,
                (
                    input_node,
                    qmap_node,
                    activation_post_process.ch_axis,
                    activation_post_process.block_size,
                    float(activation_post_process.quant_min),
                    float(activation_post_process.quant_max),
                    scale_qmap_node,
                ),
            )
            scale_node, zero_point_node, quantized_node = [
                graph.call_function(operator.getitem, (quantize_node, i))
                for i in range(3)
            ]
        quantize_node.meta["dtype"] = (
            activation_post_process.scale_dtype,
            activation_post_process.scale_dtype,
            activation_post_process.dtype,
        )

    quantized_node.meta["dtype"] = activation_post_process.dtype

    if activation_post_process.scale_dtype is not None:
        scale_node.meta["dtype"] = activation_post_process.scale_dtype
        zero_point_node.meta["dtype"] = activation_post_process.scale_dtype

    # Insert a dequantize node after the quantize node
    with graph.inserting_before(node):
        dequantized_node = graph.call_function(
            torch.ops.quantized_ops.dequantize.default,
            (
                quantized_node,
                scale_node,
                zero_point_node,
                activation_post_process.ch_axis,
                activation_post_process.block_size,
            ),
        )

    node.replace_all_uses_with(dequantized_node)
    graph.erase_node(node)

    if len(input_node.users) == 0:
        graph.erase_node(input_node)


def _eliminate_dequantize_with_no_effect(
    model: GraphModule, output_dtype: Optional[str]
):
    """Drop each dequantize of ``model`` that changes nothing: a scale of
    one and no output code table.  A dequantize of a GEMM result typed
    ``output_dtype`` (an integer accumulation) changes its dtype, so it
    stays whatever its scale.

    Args:
        model: The converted graph module, rewritten in place.
        output_dtype: The dtype a GEMM's result is typed with
            (``convert_pt2e``'s), or None for the model's.

    Returns:
        ``model``.
    """
    for node in model.graph.nodes:
        if node.target != torch.ops.quantized_ops.dequantize.default:
            continue
        source = node.args[0]
        if (
            output_dtype is not None
            and source.meta.get("dtype") == output_dtype
        ):
            continue

        scale_node = node.args[1]
        if scale_node.op != "get_attr":
            continue
        if torch.any(model.get_buffer(scale_node.target) != 1):
            continue

        # During integer quantization, the dequantize node also perform a
        # quantization to the output dtype
        output_qmap = get_arg_value(node, 6, "output_qmap")
        if output_qmap is not None:
            continue

        node.replace_all_uses_with(node.args[0])
        model.graph.erase_node(node)
        logger.info(f"Eliminate dequantize node {node} with no effect")

    model.graph.lint()
    model.graph.eliminate_dead_code()
    model.recompile()

    return model


def sink_obs_or_fq(model: GraphModule) -> GraphModule:
    """Move each observer / fake-quant on a ``get_attr`` down to its first
    use.

    An observer inserted directly on a ``get_attr`` runs at the top of the
    graph: on a parameter it keeps the dequantized value live from there
    until it is read; on a buffer the graph writes it would see the value
    before the writes rather than what its first reader reads.  Re-inserting
    it before its earliest user fixes both.

    Args:
        model: Prepared graph module, rewritten in place.

    Returns:
        The same module, recompiled.
    """
    graph = model.graph
    for node in reversed(graph.nodes):
        if not _is_obs_or_fq(node):
            continue

        input_node = node.args[0]

        # Handle double quantization case where input is also an obs or fq
        if _is_obs_or_fq(input_node):
            input_node = input_node.args[0]

        if input_node.op != "get_attr":
            continue

        order = {n: i for i, n in enumerate(graph.nodes)}
        users = list(node.users.keys())
        first_user = min(users, key=lambda n: order[n])

        with graph.inserting_before(first_user):
            new_fq = graph.node_copy(node, lambda x: x)

        logger.info(f"Replacing {node} with {new_fq} before {first_user}")

        node.replace_all_uses_with(new_fq)
        graph.erase_node(node)

    graph.lint()
    model.recompile()
    return model


def _is_mutating(node: Node) -> bool:
    """Whether ``node`` writes to one of its operands."""
    return (
        isinstance(node.target, torch._ops.OpOverload)
        and node.target._schema.is_mutable
    )


def _finish_freezing(model: GraphModule) -> None:
    """Mark ``model`` frozen and drop what the freezing left unused."""
    model.meta["frozen_weights"] = True
    model.graph.lint()
    model.recompile()
    model.delete_all_unused_submodules()


def _weight_readers(models: Sequence[GraphModule]) -> Dict[tuple, tuple]:
    """Collect every parameter's readers across ``models``.

    Graphs exported from one model hold the same tensors, so a parameter
    is keyed by its memory, ``(data_ptr, shape)``.

    Args:
        models: Prepared graph modules.

    Returns:
        ``{key: (param, fake_quants, others)}``: the parameter, the
        ``(model, node, module)`` of each fake-quant reading it, and the
        other nodes reading it.
    """
    readers = {}
    for model in models:
        modules = dict(model.named_modules())
        params = dict(model.named_parameters(remove_duplicate=False))
        for node in model.graph.nodes:
            if node.op != "get_attr" or node.target not in params:
                continue
            param = params[node.target]
            key = (param.data_ptr(), tuple(param.shape))
            _, fake_quants, others = readers.setdefault(key, (param, [], []))
            for user in node.users:
                module = _get_module(user, modules)
                if isinstance(module, FakeQuantizeBase):
                    fake_quants.append((model, user, module))
                else:
                    others.append(user)
    return readers


def _weight_values(
    param: torch.Tensor, modules: Sequence[FakeQuantizeBase]
) -> List[torch.Tensor]:
    """Quantize ``param`` through each of ``modules`` with the scale it
    holds now: fake-quant on and observer off for the call, whatever the
    module's flags say, as ``convert_pt2e`` bakes a weight."""
    values = []
    for module in modules:
        flags = module.fake_quant_enabled, module.observer_enabled
        module.enable_fake_quant(True)
        module.enable_observer(False)
        values.append(module(param))
        module.enable_fake_quant(flags[0])
        module.enable_observer(flags[1])
    return values


@torch.no_grad()
def freeze_weights(*models: GraphModule) -> List[FakeQuantizeBase]:
    """Bake each weight's fake-quantization into the weight.

    Every fake-quant reading a parameter runs once and is removed; its users
    read the fake-quantized value instead.  A buffer, such as a KV cache,
    changes between calls and is left alone.  The graphs may share parameters
    -- graphs exported from one model do -- and a shared one is quantized
    once for all of them: when every fake-quant reading it gives the same
    value and nothing else reads it, the value is written into the
    parameter itself, so every holder of the tensor (the source model, the
    other graphs) sees it too; otherwise each fake-quant's value gets a
    buffer of its own and the other readers keep the raw weight.  The
    graphs compute the same values without re-quantizing their weights on
    every forward.  Call it once every weight scale is final, i.e. after
    calibration.  A frozen graph is for evaluation only: its remaining
    fake-quants keep the enable flags they have now, and ``convert_pt2e``
    rejects it, since quantizing the weights needs the raw ones.

    Args:
        *models: Prepared graph modules, rewritten in place.

    Returns:
        The fake-quants whose weight was written in place: any other graph
        holding one of them now reads a quantized weight and must not run
        it again.
    """
    baked = []
    for param, fake_quants, others in _weight_readers(models).values():
        if not fake_quants:
            continue
        values = _weight_values(param, [m for _, _, m in fake_quants])
        if not others and all(torch.equal(values[0], v) for v in values):
            param.copy_(values[0])
            for _, node, module in fake_quants:
                node.replace_all_uses_with(node.args[0])
                node.graph.erase_node(node)
                baked.append(module)
            continue
        for (model, node, _), value in zip(fake_quants, values):
            with model.graph.inserting_before(node):
                frozen = create_getattr_from_value(
                    model, model.graph, node.args[0].target + "_frozen", value
                )
            node.replace_all_uses_with(frozen)
            model.graph.erase_node(node)

    for model in models:
        _finish_freezing(model)
    return baked


def _written_buffer(node: Node) -> Optional[str]:
    """The buffer ``node`` writes in place, by target, if it writes one."""
    if (
        _is_mutating(node)
        and isinstance(node.args[0], Node)
        and node.args[0].op == "get_attr"
    ):
        return node.args[0].target
    return None


def _fold_writes(model: GraphModule) -> Dict[Node, Node]:
    """The writes of ``model`` that fold one buffer into another, each with
    the predicate it folds under: a write to a buffer of its own contents
    with an ``index_put`` of a ``where`` that takes, where its predicate
    holds, the value another buffer is given, as a split KV cache's main
    half takes its residual's chunk (``split_kv_cache``)."""
    writes = {node: _written_buffer(node) for node in model.graph.nodes}
    given = {
        node.args[-1]: target
        for node, target in writes.items()
        if target is not None and isinstance(node.args[-1], Node)
    }
    folds = {}
    for node, target in writes.items():
        contents = node.args[-1] if target is not None else None
        if (
            not isinstance(contents, Node)
            or contents.target is not torch.ops.aten.index_put.default
        ):
            continue
        chunk = contents.args[2]
        if (
            chunk.target is torch.ops.aten.where.self
            and given.get(chunk.args[1], target) != target
        ):
            folds[node] = chunk.args[0]
    return folds


def _record_folds(model: GraphModule, predicates: List[Node]) -> torch.Tensor:
    """Make ``model`` record, in a 0-d bool buffer it writes every call,
    whether one of ``predicates`` held; returns the buffer."""
    graph = model.graph
    device = predicates[0].meta["val"].device
    with graph.inserting_before(graph.output_node()):
        each = [
            graph.call_function(torch.ops.aten.any.default, (predicate,))
            for predicate in predicates
        ]
        stacked = graph.call_function(torch.ops.aten.stack.default, (each,))
        holds = graph.call_function(torch.ops.aten.any.default, (stacked,))
        flag = create_getattr_from_value(
            model,
            graph,
            "fold_completed",
            torch.zeros((), dtype=torch.bool, device=device),
        )
        graph.call_function(torch.ops.aten.copy_.default, (flag, holds))
    return fetch_attr(model, flag.target)


@torch.no_grad()
def freeze_cache_reads(
    model: GraphModule,
) -> Optional[Tuple[Callable[[], None], torch.Tensor]]:
    """Precompute what ``model`` computes from caches that change only
    between calls, and seldom.

    A cache here is a buffer the graph folds another buffer's write into
    (``_fold_writes``): the main half of a split KV cache, which takes a
    chunk only when the residual fills.  Everything the graph computes from
    the caches and from buffers it never writes -- their fake-quants
    included -- is the same on every call until a fold: it moves into a
    module of its own, and the graph reads the results from buffers.  The
    graph keeps its folds, after the reads they follow, and records in a
    buffer whether a call folded, so its caller knows when the results are
    stale.  Freeze the weights first, so their fake-quants are not mistaken
    for such reads.

    Args:
        model: Prepared graph module, rewritten in place.

    Returns:
        None when the graph folds no buffer.  Otherwise ``(refresh,
        folded)``: ``refresh`` recomputes the results from the caches'
        current contents, to call after a step that folded or after a
        caller (a prefill) wrote the caches; ``folded`` is the 0-d bool
        buffer each call sets to whether it folded.
    """
    folds = _fold_writes(model)
    if not folds:
        return None
    graph = model.graph
    caches = {_written_buffer(node) for node in folds}
    folded = _record_folds(model, list(folds.values()))
    written = {
        _written_buffer(node)
        for node in graph.nodes
        if _written_buffer(node) is not None and node not in folds
    }
    modules = dict(model.named_modules())

    # Nodes computed only from the caches and buffers the graph never
    # writes, mapped to whether they read a cache.
    static = {}
    for node in graph.nodes:
        inputs = node.all_input_nodes
        if node.op == "get_attr":
            if node.target not in written:
                static[node] = node.target in caches
        elif all(n in static for n in inputs) and (
            (node.op == "call_function" and not _is_mutating(node))
            or isinstance(_get_module(node, modules), FakeQuantizeBase)
        ):
            static[node] = any(static[n] for n in inputs)

    results = [
        node
        for node, reads_cache in static.items()
        if reads_cache
        and node.op != "get_attr"
        and any(user not in static for user in node.users)
    ]
    needed = set()
    pending = list(results)
    while pending:
        node = pending.pop()
        if node not in needed:
            needed.add(node)
            pending.extend(node.all_input_nodes)
    compute = Graph()
    copies = {}
    for node in graph.nodes:
        if node in needed:
            copies[node] = compute.node_copy(node, lambda n: copies[n])
    compute.output(tuple(copies[n] for n in results))
    computed = GraphModule(model, compute)

    buffers = []
    for node, value in zip(results, computed()):
        with graph.inserting_before(node):
            frozen = create_getattr_from_value(
                model, graph, node.name + "_frozen", value
            )
        buffers.append(fetch_attr(model, frozen.target))
        node.replace_all_uses_with(
            frozen, delete_user_cb=lambda user: user not in static
        )
    graph.eliminate_dead_code(
        is_impure_node=lambda n: n.op in {"placeholder", "output"}
        or _is_mutating(n)
    )
    _finish_freezing(model)

    @torch.no_grad()
    def refresh():
        for buffer, value in zip(buffers, computed()):
            buffer.copy_(value)

    return refresh, folded


def swap_matmul_inputs(model: GraphModule):
    graph = model.graph
    modules = dict(model.named_modules(remove_duplicate=False))

    def get_fake_quant_mod(node: Node):
        if node.op == "call_module":
            mod = _get_module(node, modules)
            if isinstance(mod, FakeQuantizeBase):
                return mod

        return None

    target = torch.ops.aten.transpose.int

    def transpose_input(node):
        input_node = node.args[0]
        if input_node.target != target:
            with graph.inserting_before(node):
                transposed_node = graph.call_function(
                    target, (input_node, -1, -2)
                )
            node.replace_input_with(input_node, transposed_node)
        else:
            node.replace_input_with(input_node, input_node.args[0])

    for node in list(graph.nodes):
        if not is_matmul(node):
            continue

        input_node = node.args[0]
        other_node = node.args[1]

        input_fq = get_fake_quant_mod(input_node)
        other_fq = get_fake_quant_mod(other_node)

        if (
            not isinstance(other_fq, MXFakeQuantize)
            or other_fq.outlier_threshold is None
        ):
            continue

        assert (
            not isinstance(input_fq, MXFakeQuantize)
            or input_fq.outlier_threshold is None
        ), "Only one input of matmul can have outlier filter"

        node.args = (other_node, input_node)

        transpose_input(input_node)
        transpose_input(other_node)

        other_fq.ch_axis = -1
        input_fq.ch_axis = -2

        with graph.inserting_after(node):
            transposed = graph.call_function(target, (node, -1, -2))

        for user in list(node.users):
            if id(user) != id(transposed):
                user.replace_input_with(node, transposed)

    model.graph.lint()
    model.graph.eliminate_dead_code()
    model.recompile()


@torch.no_grad()
def fold_conv_bn_qat(model: GraphModule) -> None:
    """Fold each batch norm of a QAT graph into the conv before it.

    ``prepare_qat_pt2e`` leaves every conv-BN pair as the simulated fold,
    ``conv(x, fq(W * s), fq(zeros)) / s + b`` into the batch norm, with
    ``s = gamma / sqrt(running_var + eps)``.  With the running statistics
    taken as final this is ``conv(x, fq(W'), fq(b'))``, where
    ``W' = W * s`` and ``b' = (b - running_mean) * s + beta``: the fold
    writes ``W'`` and ``b'`` into the conv's parameters, points the
    fake-quants at them and removes the rest of the chain.  ``W'`` is
    computed by the graph's own nodes, so the weight fake-quant sees the
    values it was trained on.  Any other batch norm is left alone.

    Args:
        model: Graph prepared by ``prepare_qat_pt2e``, rewritten in place.
    """
    graph = model.graph
    modules = dict(model.named_modules())

    def fake_quant_input(node):
        """The node ``node`` fake-quantizes, or ``node`` itself."""
        if isinstance(_get_module(node, modules), FakeQuantizeBase):
            return node.args[0]
        return node

    def value(node):
        """``node``'s value, computed from the parameters it reads."""
        if node.op == "get_attr":
            return fetch_attr(model, node.target)
        args = map_arg(node.args, value)
        return node.target(*args, **map_arg(node.kwargs, value))

    for bn in list(graph.nodes):
        if bn.target != torch.ops.aten.batch_norm.default:
            continue
        add_bias = bn.args[0]
        if (
            add_bias.target != torch.ops.aten.add.Tensor
            or add_bias.args[0].target != torch.ops.aten.div.Tensor
        ):
            continue
        divide = add_bias.args[0]
        conv = fake_quant_input(divide.args[0])
        if conv.target != torch.ops.aten.conv2d.default:
            continue
        scaled_weight = fake_quant_input(conv.args[1])
        zeros = fake_quant_input(conv.args[2])
        weight, bias = scaled_weight.args[0], zeros.args[0]

        scale = value(divide.args[1]).flatten()
        mean, beta = value(bn.args[3]), value(bn.args[2])
        value(weight).copy_(value(scaled_weight))
        bias_value = value(bias)
        bias_value.copy_((bias_value - mean) * scale + beta)

        scaled_weight.replace_all_uses_with(weight)
        zeros.replace_all_uses_with(bias)
        # Any fake-quant on the conv output now quantizes the folded output.
        bn.replace_all_uses_with(divide.args[0])
        graph.erase_node(bn)

    graph.eliminate_dead_code()
    model.recompile()


@torch.no_grad()
def _plan_weights(
    models: Sequence[GraphModule], mismatched_weights: str
) -> None:
    """Decide how ``convert_pt2e`` quantizes each parameter of ``models``.

    The decision is written per graph into ``meta["weight_plan"]``, keyed
    by the parameter's ``get_attr`` target.  A parameter read by one
    fake-quant per graph, all giving the same value, and by no other node,
    is quantized in place through one of them (``"bake"``); the others
    just drop their fake-quant (``"baked"``).  Otherwise every fake-quant
    gets ``mismatched_weights``: its graph's own quantized buffer
    (``"copy"``) or a quantize node run every forward (``"dynamic"``).  A
    ``get_attr`` absent from the plan is baked.  A block-quantized weight
    (microscaling, group-wise affine) has no in-place form: a shared one is
    stored once, in buffers every graph reads (``_weight_buffers``), a
    ``"copy"`` one in each graph's own.

    Args:
        models: Prepared graph modules, which may share parameters.
        mismatched_weights: ``"copy"`` or ``"dynamic"``.
    """
    for model in models:
        model.meta["weight_plan"] = {}
    for param, fake_quants, others in _weight_readers(models).values():
        if not fake_quants:
            continue
        values = _weight_values(param, [m for _, _, m in fake_quants])
        shared = (
            not others
            and len({id(m) for m, _, _ in fake_quants}) == len(fake_quants)
            and all(torch.equal(values[0], v) for v in values)
        )
        for i, (model, node, _) in enumerate(fake_quants):
            if not shared:
                action = mismatched_weights
            else:
                action = "bake" if i == 0 else "baked"
            model.meta["weight_plan"][node.args[0].target] = action


def convert_pt2e(
    model: Union[GraphModule, Sequence[GraphModule]],
    accumulation_dtype: Optional[str] = None,
    eliminate_no_effect: bool = True,
    mismatched_weights: str = "copy",
):
    """Replace every fake-quant of the prepared graph(s) with its quantized
    form: a weight is quantized once, at convert, an activation by a
    quantize node in the graph, and a GEMM's result is dequantized after
    it.

    Several graphs exported from one model share its parameters, so they
    are converted together: a parameter is quantized once for all of them
    -- in place, or into buffers every graph reads -- only when every
    fake-quant reading it agrees and nothing else reads it (see
    ``_plan_weights``); otherwise ``mismatched_weights`` says whether each
    graph gets its own quantized copy or quantizes the weight at run time.

    Args:
        model: A prepared graph module, or several that may share
            parameters; rewritten in place.
        accumulation_dtype: The name of the dtype the matrix unit
            accumulates in, or None.  An integer (``int24``) types each
            quantized GEMM's result, which its dequantize reads through
            that dtype's table; a float decides the dtype the dequantize
            reads (``matrix_result_dtype``), which ``type_gemm_results``
            gives the GEMM once it is converted.
        eliminate_no_effect: Drop dequantize nodes whose scale is one, but
            one of a GEMM result typed with an integer accumulation, which
            changes its dtype.
        mismatched_weights: ``"copy"`` or ``"dynamic"``.

    Returns:
        ``model``, converted.

    Raises:
        ValueError: A graph was frozen by ``freeze_weights``, or
            ``mismatched_weights`` is neither value.
        RuntimeError: An outlier filter's threshold was never calibrated
            (``_check_outlier_thresholds_calibrated``); nothing is
            converted.  A per-tensor or per-channel fake-quant whose scale
            was never computed from data is only warned about
            (``_check_scales_observed``).
    """
    if mismatched_weights not in ("copy", "dynamic"):
        raise ValueError(
            f"mismatched_weights must be 'copy' or 'dynamic', not "
            f"{mismatched_weights!r}"
        )
    models = [model] if isinstance(model, GraphModule) else list(model)
    if any(graph_module.meta.get("frozen_weights") for graph_module in models):
        raise ValueError(
            "convert_pt2e needs the raw weights that freeze_weights "
            "replaced; convert a graph that was not frozen"
        )
    _check_scales_observed(models)
    _check_outlier_thresholds_calibrated(models)
    for graph_module in models:
        fold_conv_bn_qat(graph_module)
        swap_matmul_inputs(graph_module)
    _plan_weights(models, mismatched_weights)
    _plan_shared_state(models)
    # The block-quantized weights the graphs share (``_weight_buffers``).
    weight_buffers = {}
    for graph_module in models:
        graph_module.meta["weight_buffers"] = weight_buffers
    accumulation = (
        None if accumulation_dtype is None else parse_dtype(accumulation_dtype)
    )
    float_accumulation, output_dtype = None, accumulation_dtype
    if isinstance(accumulation, torch.dtype):
        float_accumulation, output_dtype = accumulation, None
    for graph_module in models:
        _convert_graph(
            graph_module, output_dtype, float_accumulation, eliminate_no_effect
        )
        del graph_module.meta["weight_plan"]
        del graph_module.meta["weight_buffers"]
    return model


def _plan_shared_state(models: Sequence[GraphModule]) -> None:
    """Quantize at run time, in every graph of ``models``, each buffer any
    of them writes (``share_state``): a state changes between calls, so no
    graph may bake it once at convert.

    Args:
        models: The graphs ``_plan_weights`` planned; each one's
            ``meta["weight_plan"]`` gains ``"dynamic"`` for such a buffer.
    """
    share_state(models)
    for model in models:
        for target in state_buffers(model):
            model.meta["weight_plan"][target] = "dynamic"


def _check_scales_observed(models: Sequence[GraphModule]) -> None:
    """Warn about every per-tensor or per-channel fake-quant whose scale was
    never computed from data (``has_observed_scale``), naming its input,
    its readers and its spec; convert then proceeds with the scale each
    has.  An all-zero weight is not named: it quantizes to zero at any
    scale; nor is an activation every observed call saw all zero.

    Args:
        models: The prepared graph modules ``convert_pt2e`` was given.
    """
    unobserved = []
    for model in models:
        for node in model.graph.find_nodes(op="call_module"):
            module = model.get_submodule(node.target)
            if (
                not isinstance(module, FusedAmaxObsFakeQuantize)
                or module.has_observed_scale()
            ):
                continue
            source = node.args[0]
            if (
                _is_weight(model, source)
                and not fetch_attr(model, source.target).any()
            ):
                continue
            history = module.amax_history
            if history.numel() and not history.any():
                continue
            readers = ", ".join(user.name for user in node.users)
            entry = (
                f"{node.target} quantizes {source.name} for {readers} with "
                f"{module.dtype},qs={module.qscheme.value}"
            )
            if entry not in unobserved:
                unobserved.append(entry)
    if unobserved:
        listing = "".join(f"\n  {entry}" for entry in unobserved)
        logger.warning(
            "These per-tensor or per-channel fake-quants never computed "
            "their scale from data, which is still the initial 1.0; a call "
            "quantizes with the scale of the inputs observed before it, so "
            "calibrate them on more batches before convert_pt2e:" + listing
        )


def _check_outlier_thresholds_calibrated(models: Sequence[GraphModule]) -> None:
    """Refuse to convert an outlier filter calibrated by fraction
    (``outlier_pct``) whose threshold is still 0, the value before any
    calibration, before anything is converted, so the graphs can be
    calibrated and converted again.  A calibration whose every input was
    all zero leaves 0 too, and is refused alike: nothing records it.

    Args:
        models: The prepared graph modules ``convert_pt2e`` was given.

    Raises:
        RuntimeError: Naming every such fake-quant, its input, its readers
            and its outlier fraction.
    """
    uncalibrated = []
    for model in models:
        for node in model.graph.find_nodes(op="call_module"):
            module = model.get_submodule(node.target)
            if (
                not isinstance(module, MXFakeQuantize)
                or module.outlier_pct is None
                or module.outlier_threshold.any()
            ):
                continue
            readers = ", ".join(user.name for user in node.users)
            entry = (
                f"{node.target} quantizes {node.args[0].name} for {readers} "
                f"with outlier_pct={module.outlier_pct}"
            )
            if entry not in uncalibrated:
                uncalibrated.append(entry)
    if uncalibrated:
        listing = "".join(f"\n  {entry}" for entry in uncalibrated)
        raise RuntimeError(
            "These outlier filters never calibrated their threshold, which "
            "is still the initial 0 and would filter nothing; calibrate them "
            "with the observer on before convert_pt2e:" + listing
        )


def _convert_graph(
    model: GraphModule,
    output_dtype: Optional[str],
    float_accumulation: Optional[torch.dtype],
    eliminate_no_effect: bool,
) -> None:
    """Rewrite one planned graph's fake-quants (see ``convert_pt2e``):
    ``output_dtype`` names an integer accumulation and
    ``float_accumulation`` is a float one; None for none."""
    modules = dict(model.named_modules(remove_duplicate=False))

    for node in list(model.graph.nodes):
        if node.op != "call_module":
            continue
        mod = _get_module(node, modules)
        assert mod is not None
        if not isinstance(mod, FakeQuantizeBase):
            continue
        if isinstance(mod, MXFakeQuantize) and mod.rht_axis is not None:
            raise NotImplementedError(
                "The random Hadamard transform has no lowering yet"
            )
        if isinstance(mod, MXFakeQuantize) and mod.stochastic_rounding:
            raise NotImplementedError("Stochastic rounding has no lowering yet")
        # A weight left to run time keeps its quantize past the constant
        # fold: the ops the rewrite adds on it are marked.
        weight = node.args[0]
        run_time = weight.op == "get_attr" and (
            model.meta["weight_plan"].get(weight.target) == "dynamic"
        )
        readers = set(weight.users)
        if isinstance(mod, MXFakeQuantize):
            replace_observer_with_quantize_mx_node_decomposed(
                model, node, modules
            )
        elif isinstance(mod, GroupWiseAffineFakeQuantize):
            _replace_observer_with_groupwise_affine_q_dq_node_decomposed(
                model, node, modules
            )
        else:
            _replace_observer_with_quantize_dequantize_node_decomposed(
                model, node, modules, output_dtype, float_accumulation
            )
        if run_time:
            for user in set(weight.users) - readers:
                user.meta[RUN_TIME_WEIGHT_QUANTIZE] = True

    if eliminate_no_effect:
        _eliminate_dequantize_with_no_effect(model, output_dtype)

    model.graph.lint()
    # An in-place write (a state ``copy_``, a KV-cache ``index_copy_``) may
    # have no reader but is the program's effect, so it stays; every other
    # node kept only for its side effects goes with the dead code.
    model.graph.eliminate_dead_code(
        is_impure_node=lambda n: n.op in {"placeholder", "output"}
        or _is_mutating(n)
    )
    model.recompile()
    model.delete_all_unused_submodules()
