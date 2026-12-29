from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch.fx import Node
from torchao.quantization.pt2e.quantizer import QuantizationAnnotation
from torchao.quantization.pt2e.quantizer.utils import (
    annotate_input_qspec_map as _annotate_input_qspec_map,
)
from torchao.quantization.pt2e.quantizer.utils import (
    annotate_output_qspec as _annotate_output_qspec,
)

from voyager_compiler.ops import is_grouped_mm
from voyager_compiler.quantization.quantizer.quantizer import (
    DerivedQuantizationSpec,
    QScheme,
    QuantizationSpec,
)

_SDPA = torch.ops.aten.scaled_dot_product_attention.default
# The fused attention ops a joint training graph traces
# ``scaled_dot_product_attention`` into; each reads the query, key and value
# first.
FUSED_SDPA = (
    torch.ops.aten._scaled_dot_product_flash_attention.default,
    torch.ops.aten._scaled_dot_product_efficient_attention.default,
    torch.ops.aten._scaled_dot_product_cudnn_attention.default,
    torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default,
)
# Their backwards; each reads the forward's query, key and value as its
# arguments 1 to 3.
FUSED_SDPA_BACKWARD = (
    torch.ops.aten._scaled_dot_product_flash_attention_backward.default,
    torch.ops.aten._scaled_dot_product_efficient_attention_backward.default,
    torch.ops.aten._scaled_dot_product_cudnn_attention_backward.default,
    torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward.default,
)
# ``split_kv_cache`` spells a decode graph's attention as the twin, with its
# residual operands; it takes the same annotation.
_SDPA_OPS = (
    _SDPA,
    torch.ops.quantized_ops.sdpa_mx.default,
    *FUSED_SDPA,
    *FUSED_SDPA_BACKWARD,
)


def object_type(node: Node):
    """The op ``node`` calls, a fused attention op or its backward counting
    as ``scaled_dot_product_attention``, so a config set on it reaches the
    attention of a joint training graph."""
    if node.target in (*FUSED_SDPA, *FUSED_SDPA_BACKWARD):
        return _SDPA
    return node.target


# In the absence of better name, just winging it with QuantizationConfig
@dataclass(eq=True, frozen=True)
class QuantizationConfig:
    """Specs for an op's operands.

    A GEMM of quantized training has each operand tagged with its type in
    ``meta["operand_types"]``; its operands take ``input_activation``,
    ``weight`` or ``error`` by that type.  Elsewhere a matmul's second
    operand takes ``weight``.

    ``random_hadamard_transform`` names the GEMM kinds -- ``"fprop"``,
    ``"dgrad"``, ``"wgrad"``, from ``meta["gemm_kind"]``, and ``"fprop"``
    for a GEMM outside quantized training -- whose two operands are each
    rotated along their contraction axis before they are quantized, which
    their microscaling specs carry out.
    """

    input_activation: Optional[QuantizationSpec]
    output_activation: Optional[QuantizationSpec]
    weight: Optional[QuantizationSpec]
    bias: Optional[QuantizationSpec]
    error: Optional[QuantizationSpec] = None
    random_hadamard_transform: Tuple[str, ...] = ()


def _set_ch_axis(qspec: Optional[QuantizationSpec], ch_axis: int):
    """``qspec`` blocked along ``ch_axis``, if its scheme blocks along one.

    A spec naming several axes, e.g. ``ax=(0,1)`` for square weight blocks,
    is the user's choice of block and is kept as given.
    """
    if (
        qspec is None
        or qspec.qscheme
        not in (QScheme.MICROSCALING, QScheme.GROUP_WISE_AFFINE)
        or isinstance(qspec.ch_axis, tuple)
    ):
        return qspec
    return replace(qspec, ch_axis=ch_axis)


def _typed_specs(node: Node, config: QuantizationConfig, axes):
    """Specs of a training GEMM's two operands, by their tagged types.

    Args:
        node: GEMM with ``meta["operand_types"]``.
        config: Gives each type its spec.
        axes: Each operand's contraction axis, which its spec is blocked
            along.

    Returns:
        The two operands' specs.
    """
    specs = {
        "activation": config.input_activation,
        "weight": config.weight,
        "error": config.error,
    }
    return [
        _set_ch_axis(specs[kind], axis)
        for kind, axis in zip(node.meta["operand_types"], axes)
    ]


def _rotated(specs, axes, node: Node, config: QuantizationConfig):
    """``specs`` rotated along their ``axes`` if ``config`` rotates
    ``node``'s GEMM kind.

    Args:
        specs: The GEMM's two operand specs.
        axes: Each operand's contraction axis.
        node: The GEMM.
        config: Names the GEMM kinds that are rotated.

    Returns:
        The two specs, each with ``rht_axis`` set to its axis if the GEMM is
        rotated.
    """
    if (
        node.meta.get("gemm_kind", "fprop")
        not in config.random_hadamard_transform
    ):
        return specs
    return [
        None if spec is None else replace(spec, rht_axis=axis)
        for spec, axis in zip(specs, axes)
    ]


# The axis of a conv's input, and of its weight, that it contracts.
_CONV_CHANNELS = (1, 1)

OperatorPatternType = List[Callable]
OperatorPatternType.__module__ = __name__

AnnotatorType = Callable[
    [
        torch.fx.GraphModule,
        Optional[QuantizationConfig],
        Optional[Callable[[Node], bool]],
    ],
    Optional[List[List[Node]]],
]
OP_TO_ANNOTATOR: Dict[str, AnnotatorType] = {}


def register_annotator(op: str):
    def decorator(annotator: AnnotatorType):
        OP_TO_ANNOTATOR[op] = annotator

    return decorator


def _is_annotated(nodes: List[Node]):
    """
    Given a list of nodes (that represents an operator pattern),
    check if any of the node is annotated, return True if any of the node
    is annotated, otherwise return False
    """
    annotated = False
    for node in nodes:
        annotated = annotated or (
            "quantization_annotation" in node.meta
            and node.meta["quantization_annotation"]._annotated
        )
    return annotated


def _mark_nodes_as_annotated(nodes: List[Node]):
    for node in nodes:
        if node is not None:
            if "quantization_annotation" not in node.meta:
                node.meta["quantization_annotation"] = QuantizationAnnotation()
            node.meta["quantization_annotation"]._annotated = True


@register_annotator("linear")
def _annotate_linear(
    gm: torch.fx.GraphModule,
    quantization_config: Optional[QuantizationConfig],
    filter_fn: Optional[Callable[[Node], bool]] = None,
) -> Optional[List[List[Node]]]:
    annotated_partitions = []
    input_act_qspec = quantization_config.input_activation
    output_act_qspec = quantization_config.output_activation
    weight_qspec = quantization_config.weight
    bias_qspec = quantization_config.bias
    for node in gm.graph.nodes:
        if (
            node.op != "call_function"
            or node.target != torch.ops.aten.linear.default
        ):
            continue
        if filter_fn and not filter_fn(node):
            continue
        act_node = node.args[0]
        weight_node = node.args[1]
        bias_node = None
        if len(node.args) > 2:
            bias_node = node.args[2]
        act_spec, weight_spec = input_act_qspec, weight_qspec
        if "operand_types" in node.meta:
            act_spec, weight_spec = _typed_specs(
                node, quantization_config, (-1, -1)
            )
        act_spec, weight_spec = _rotated(
            [act_spec, weight_spec], (-1, -1), node, quantization_config
        )

        if isinstance(quantization_config.bias, DerivedQuantizationSpec):
            bias_qspec = replace(
                quantization_config.bias,
                derived_from=[(act_node, node), (weight_node, node)],
            )

        if _is_annotated([node]) is False:  # type: ignore[list-item]
            _annotate_input_qspec_map(
                node,
                act_node,
                act_spec,
            )
            _annotate_input_qspec_map(
                node,
                weight_node,
                weight_spec,
            )
            nodes_to_mark_annotated = [node, weight_node]
            if bias_node:
                _annotate_input_qspec_map(
                    node,
                    bias_node,
                    bias_qspec,
                )
                nodes_to_mark_annotated.append(bias_node)
            _annotate_output_qspec(node, output_act_qspec)
            _mark_nodes_as_annotated(nodes_to_mark_annotated)
            annotated_partitions.append(nodes_to_mark_annotated)

    return annotated_partitions


@register_annotator("conv")
def _annotate_conv(
    gm: torch.fx.GraphModule,
    quantization_config: Optional[QuantizationConfig],
    filter_fn: Optional[Callable[[Node], bool]] = None,
) -> Optional[List[List[Node]]]:
    annotated_partitions = []
    for n in gm.graph.nodes:
        if n.op != "call_function" or n.target not in [
            torch.ops.aten.conv1d.default,
            torch.ops.aten.conv2d.default,
        ]:
            continue
        conv_node = n

        input_spec = quantization_config.input_activation
        weight_spec = quantization_config.weight
        if "operand_types" in n.meta:
            input_spec, weight_spec = _typed_specs(
                n, quantization_config, _CONV_CHANNELS
            )

        input_qspec_map = {}
        input_act = conv_node.args[0]
        assert isinstance(input_act, Node)
        input_qspec_map[input_act] = input_spec

        weight = conv_node.args[1]
        assert isinstance(weight, Node)
        input_qspec_map[weight] = weight_spec

        # adding weight node to the partition as well
        partition = [conv_node, conv_node.args[1]]

        bias_qspec = quantization_config.bias
        if isinstance(bias_qspec, DerivedQuantizationSpec):
            bias_qspec = replace(
                quantization_config.bias,
                derived_from=[(input_act, n), (weight, n)],
            )

        bias = conv_node.args[2] if len(conv_node.args) > 2 else None
        if isinstance(bias, Node):
            input_qspec_map[bias] = bias_qspec
            partition.append(bias)

        if _is_annotated([n]):
            continue

        if filter_fn and not filter_fn(n):
            continue

        conv_node.meta["quantization_annotation"] = QuantizationAnnotation(
            input_qspec_map=input_qspec_map,
            output_qspec=quantization_config.output_activation,
            _annotated=True,
        )
        _mark_nodes_as_annotated(partition)
        annotated_partitions.append(partition)
    return annotated_partitions


@register_annotator("matmul")
def _annotate_matmul(
    gm: torch.fx.GraphModule,
    quantization_config: Optional[QuantizationConfig],
    filter_fn: Optional[Callable[[Node], bool]] = None,
) -> Optional[List[List[Node]]]:
    annotated_partitions = []
    input_act_qspec = quantization_config.input_activation
    output_act_qspec = quantization_config.output_activation
    weight_qspec = quantization_config.weight
    for node in gm.graph.nodes:
        if (
            node.op != "call_function"
            or node.target != torch.ops.aten.matmul.default
        ):
            continue
        if filter_fn and not filter_fn(node):
            continue
        if _is_annotated([node]):
            continue

        # We use weight_qspec for the second input to differentiate
        # the two inputs of torch.matmul
        specs = [input_act_qspec, weight_qspec]
        if "operand_types" in node.meta:
            specs = _typed_specs(node, quantization_config, (-1, -2))
        specs = _rotated(specs, (-1, -2), node, quantization_config)
        input_qspec_map = {}
        input_act0 = node.args[0]
        if isinstance(input_act0, Node):
            input_qspec_map[input_act0] = specs[0]

        input_act1 = node.args[1]
        if isinstance(input_act1, Node):
            input_qspec_map[input_act1] = specs[1]
        node.meta["quantization_annotation"] = QuantizationAnnotation(
            input_qspec_map=input_qspec_map,
            output_qspec=output_act_qspec,
            _annotated=True,
        )
        annotated_partitions.append(node)
    return annotated_partitions


@register_annotator("grouped_mm")
def _annotate_grouped_mm(
    gm: torch.fx.GraphModule,
    quantization_config: Optional[QuantizationConfig],
    filter_fn: Optional[Callable[[Node], bool]] = None,
) -> Optional[List[List[Node]]]:
    """The rows and the weights of a mixture's experts. A GEMM by one matrix,
    which groups its reduction instead, stays as it is."""
    annotated_partitions = []
    for node in gm.graph.nodes:
        if (
            not is_grouped_mm(node)
            or node.args[1].meta["val"].dim() != 3
            or _is_annotated([node])
            or filter_fn
            and not filter_fn(node)
        ):
            continue
        rows = quantization_config.input_activation
        if rows is not None and rows.outlier_threshold is not None:
            # No unit takes a sparse part by group: it stays in the codes.
            rows = replace(rows, outlier_threshold=None)
        input_node, weight_node = node.args[:2]
        _annotate_input_qspec_map(node, input_node, rows)
        _annotate_input_qspec_map(node, weight_node, quantization_config.weight)
        _annotate_output_qspec(node, quantization_config.output_activation)
        _mark_nodes_as_annotated([node, weight_node])
        annotated_partitions.append([node, weight_node])
    return annotated_partitions


@register_annotator("sdpa")
def _annotate_sdpa(
    gm: torch.fx.GraphModule,
    quantization_config: Optional[QuantizationConfig],
    filter_fn: Optional[Callable[[Node], bool]] = None,
) -> Optional[List[List[Node]]]:
    """Annotate ``scaled_dot_product_attention`` like the two matmuls it
    stands for: the query takes the input activation spec, the key and the
    value the weight spec.  The key is passed ``[keys, head_dim]`` and
    contracts along its last axis, so its blocks go there rather than on
    the axis the spec names for a ``[contraction, out]`` operand; the value
    contracts along the keys, as the spec says.  ``sdpa_mx`` quantizes the
    probabilities inside the kernel with the query's spec; a fused attention
    in a training graph leaves them unquantized.  Its backward reads its
    forward's query, key and value, and, annotated alike, reads them
    through the forward's fake-quants."""
    annotated_partitions = []
    input_act_qspec = quantization_config.input_activation
    output_act_qspec = quantization_config.output_activation
    weight_qspec = quantization_config.weight
    key_qspec = (
        replace(weight_qspec, ch_axis=-1) if weight_qspec is not None else None
    )
    for node in gm.graph.nodes:
        if node.op != "call_function" or node.target not in _SDPA_OPS:
            continue
        if filter_fn and not filter_fn(node):
            continue
        if _is_annotated([node]):
            continue

        operands = (
            node.args[1:4]
            if node.target in FUSED_SDPA_BACKWARD
            else node.args[:3]
        )
        query, key, value = operands
        node.meta["quantization_annotation"] = QuantizationAnnotation(
            input_qspec_map={
                query: input_act_qspec,
                key: key_qspec,
                value: weight_qspec,
            },
            output_qspec=output_act_qspec,
            _annotated=True,
        )
        annotated_partitions.append(node)
    return annotated_partitions


@register_annotator("residual")
def _annotate_residual(
    gm: torch.fx.GraphModule,
    quantization_config: Optional[QuantizationConfig],
    filter_fn: Optional[Callable[[Node], bool]] = None,
) -> Optional[List[List[Node]]]:
    node_order = {node: i for i, node in enumerate(gm.graph.nodes)}
    annotated_partitions = []
    for node in gm.graph.nodes:
        if node.op != "call_function" or node.target not in [
            torch.ops.aten.add.Tensor,
            torch.ops.aten.add_.Tensor,
        ]:
            continue
        add_node = node
        partition = [add_node]

        if _is_annotated(partition):
            continue

        if filter_fn and any(not filter_fn(n) for n in partition):
            continue

        input_act_qspec = quantization_config.input_activation
        output_act_qspec = quantization_config.output_activation

        input_act0 = add_node.args[0]
        input_act1 = add_node.args[1]

        if (
            not isinstance(input_act0, Node)
            or not isinstance(input_act1, Node)
            or input_act0.op == "get_attr"
            or input_act1.op == "get_attr"
            or input_act0.meta["val"].shape != input_act1.meta["val"].shape
        ):
            continue

        node_to_quantize = (
            input_act0
            if node_order[input_act0] < node_order[input_act1]
            else input_act1
        )
        input_qspec_map = {node_to_quantize: input_act_qspec}

        add_node.meta["quantization_annotation"] = QuantizationAnnotation(
            input_qspec_map=input_qspec_map,
            output_qspec=output_act_qspec,
            _annotated=True,
        )
        annotated_partitions.append(partition)
    return annotated_partitions


@register_annotator("add")
def _annotate_add(
    gm: torch.fx.GraphModule,
    quantization_config: Optional[QuantizationConfig],
    filter_fn: Optional[Callable[[Node], bool]] = None,
) -> Optional[List[List[Node]]]:
    annotated_partitions = []
    for node in gm.graph.nodes:
        if node.op != "call_function" or node.target not in [
            torch.ops.aten.add.Tensor,
            torch.ops.aten.add_.Tensor,
        ]:
            continue
        add_node = node
        partition = [add_node]

        if _is_annotated(partition):
            continue

        if filter_fn and any(not filter_fn(n) for n in partition):
            continue

        input_act_qspec = quantization_config.input_activation
        output_act_qspec = quantization_config.output_activation

        input_qspec_map = {}
        input_act0 = add_node.args[0]
        if isinstance(input_act0, Node):
            input_qspec_map[input_act0] = input_act_qspec

        input_act1 = add_node.args[1]
        if isinstance(input_act1, Node):
            input_qspec_map[input_act1] = input_act_qspec

        add_node.meta["quantization_annotation"] = QuantizationAnnotation(
            input_qspec_map=input_qspec_map,
            output_qspec=output_act_qspec,
            _annotated=True,
        )
        annotated_partitions.append(partition)
    return annotated_partitions


@register_annotator("mul")
def _annotate_mul(
    gm: torch.fx.GraphModule,
    quantization_config: Optional[QuantizationConfig],
    filter_fn: Optional[Callable[[Node], bool]] = None,
) -> Optional[List[List[Node]]]:
    annotated_partitions = []
    for node in gm.graph.nodes:
        if node.op != "call_function" or node.target not in [
            torch.ops.aten.mul.Tensor,
            torch.ops.aten.mul_.Tensor,
        ]:
            continue

        mul_node = node
        partition = [mul_node]
        if _is_annotated(partition):
            continue

        if filter_fn and any(not filter_fn(n) for n in partition):
            continue

        input_act_qspec = quantization_config.input_activation
        output_act_qspec = quantization_config.output_activation

        input_qspec_map = {}
        input_act0 = mul_node.args[0]
        if isinstance(input_act0, Node):
            input_qspec_map[input_act0] = input_act_qspec

        input_act1 = mul_node.args[1]
        if isinstance(input_act1, Node):
            input_qspec_map[input_act1] = input_act_qspec

        mul_node.meta["quantization_annotation"] = QuantizationAnnotation(
            input_qspec_map=input_qspec_map,
            output_qspec=output_act_qspec,
            _annotated=True,
        )
        annotated_partitions.append(partition)
    return annotated_partitions


@register_annotator("softmax")
def _annotate_softmax(
    gm: torch.fx.GraphModule,
    quantization_config: Optional[QuantizationConfig],
    filter_fn: Optional[Callable[[Node], bool]] = None,
) -> Optional[List[List[Node]]]:
    annotated_partitions = []
    input_act_qspec = quantization_config.input_activation
    output_act_qspec = quantization_config.output_activation
    for node in gm.graph.nodes:
        if (
            node.op != "call_function"
            or node.target != torch.ops.aten.softmax.int
        ):
            continue

        partition = [node]
        if _is_annotated(partition):
            continue

        if filter_fn and any(not filter_fn(n) for n in partition):
            continue

        input_qspec_map = {}
        input_act = node.args[0]
        assert isinstance(input_act, Node)
        input_qspec_map[input_act] = input_act_qspec

        node.meta["quantization_annotation"] = QuantizationAnnotation(
            input_qspec_map=input_qspec_map,
            output_qspec=output_act_qspec,
            _annotated=True,
        )
        annotated_partitions.append(partition)
    return annotated_partitions


@register_annotator("layer_norm")
def _annotate_layer_norm(
    gm: torch.fx.GraphModule,
    quantization_config: Optional[QuantizationConfig],
    filter_fn: Optional[Callable[[Node], bool]] = None,
) -> Optional[List[List[Node]]]:
    annotated_partitions = []
    input_act_qspec = quantization_config.input_activation
    output_act_qspec = quantization_config.output_activation
    weight_qspec = quantization_config.weight
    bias_qspec = quantization_config.bias
    for node in gm.graph.nodes:
        if node.target not in (
            torch.ops.aten.layer_norm.default,
            torch.ops.aten.rms_norm.default,
        ):
            continue

        partition = [node]
        if _is_annotated(partition):
            continue

        if filter_fn and any(not filter_fn(n) for n in partition):
            continue

        input_qspec_map = {}
        act_node = node.args[0]
        assert isinstance(act_node, Node)
        input_qspec_map[act_node] = input_act_qspec

        # A layer_norm's weight and bias; an rms_norm's weight and eps.
        for param, qspec in zip(node.args[2:4], (weight_qspec, bias_qspec)):
            if isinstance(param, Node):
                input_qspec_map[param] = qspec

        node.meta["quantization_annotation"] = QuantizationAnnotation(
            input_qspec_map=input_qspec_map,
            output_qspec=output_act_qspec,
            _annotated=True,
        )
        annotated_partitions.append(partition)
    return annotated_partitions


@register_annotator("activation")
def _annotate_activation(
    gm: torch.fx.GraphModule,
    quantization_config: Optional[QuantizationConfig],
    filter_fn: Optional[Callable[[Node], bool]] = None,
) -> Optional[List[List[Node]]]:
    annotated_partitions = []
    input_act_qspec = quantization_config.input_activation
    output_act_qspec = quantization_config.output_activation
    for node in gm.graph.nodes:
        if node.op != "call_function" or node.target not in [
            torch.ops.aten.relu.default,
            torch.ops.aten.sigmoid.default,
            torch.ops.aten.tanh.default,
            torch.ops.aten.hardswish.default,
            torch.ops.aten.hardtanh.default,
            torch.ops.aten.silu.default,
            torch.ops.aten.gelu.default,
            torch.ops.aten.relu_.default,
            torch.ops.aten.sigmoid_.default,
            torch.ops.aten.tanh_.default,
            torch.ops.aten.hardswish_.default,
            torch.ops.aten.hardtanh_.default,
            torch.ops.aten.silu_.default,
            torch.ops.aten.gelu_.default,
        ]:
            continue

        partition = [node]
        if _is_annotated(partition):
            continue

        if filter_fn and any(not filter_fn(n) for n in partition):
            continue

        input_qspec_map = {}
        act_node = node.args[0]
        assert isinstance(act_node, Node)
        input_qspec_map[act_node] = input_act_qspec

        node.meta["quantization_annotation"] = QuantizationAnnotation(
            input_qspec_map=input_qspec_map,
            output_qspec=output_act_qspec,
            _annotated=True,
        )
        annotated_partitions.append(partition)
    return annotated_partitions
