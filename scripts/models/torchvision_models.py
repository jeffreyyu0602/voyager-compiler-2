"""torchvision classifier family (``compile_model.py <torchvision name>``):
resnet, mobilenet and any other ``torchvision.models`` constructor."""

import torch
from torchvision import models

from voyager_compiler import (
    DerivedQuantizationSpec,
    QuantizationConfig,
    QuantizationSpec,
    Program,
    Stage,
    derive_bias_qparams_fn,
)
from voyager_compiler.cli_args import model_dtype

from .image import (
    ImageFamily,
    fuse_conv_bn,
    quantize_first_layer_per_tensor,
)

# The padding mobilenet's first conv takes once its 3x3 kernel is padded to
# the 7x7 the accelerator runs.
MOBILENET_STEM_PADDING = (3, 3)
MOBILENET_KERNEL_PADDING = (2, 2, 2, 2)


def load_model(args):
    """The torchvision model ``args.model``, with the weights
    ``--model_name_or_path`` names (torchvision's default ones when unset),
    or random ones under ``--random_weights``."""
    if args.random_weights:
        model = models.__dict__[args.model](weights=None).eval()
    else:
        if args.model_name_or_path is None:
            args.model_name_or_path = "DEFAULT"
        try:
            model = models.__dict__[args.model](
                weights=args.model_name_or_path
            ).eval()
        except Exception:
            model = models.__dict__[args.model](pretrained=True).eval()
            if args.model_name_or_path:
                checkpoint = torch.load(
                    args.model_name_or_path, map_location="cpu"
                )
                model.load_state_dict(checkpoint["state_dict"], strict=False)

    return model.to(model_dtype(args))


def use_maxpool_2x2(model):
    """Make every max pool of ``model`` the 2x2, stride-2 one the
    accelerator runs."""
    for module in model.modules():
        if isinstance(module, torch.nn.MaxPool2d):
            module.kernel_size = 2
            module.stride = 2
            module.padding = 0


def prepare_mobilenet(model, quantizer, activation):
    """Leave mobilenet's classifier unquantized, quantize its first conv
    per tensor in int8 under a microscaling ``activation``, and pad that
    conv's kernel to 7x7."""
    quantizer.set_module_name("classifier", None)
    if activation is not None and "microscaling" in activation:
        qspec = QuantizationSpec.from_str("int8,qs=per_tensor_symmetric")
        bias_qspec = DerivedQuantizationSpec(
            derived_from=None,
            derive_qparams_fn=derive_bias_qparams_fn,
            dtype=None,
        )
        qconfig = QuantizationConfig(qspec, None, qspec, bias_qspec)
        quantizer.set_module_name("features.0.0", qconfig)
    stem = model.features[0][0]
    stem.padding = MOBILENET_STEM_PADDING
    stem.weight.data = torch.nn.functional.pad(
        stem.weight.data, MOBILENET_KERNEL_PADDING
    )


class TorchvisionClassifier(ImageFamily):
    """A torchvision ImageNet classifier."""

    PREPROCESSING = "resnet"

    def load(self):
        return load_model(self.args)

    def program(self, quantizer, names):
        args = self.args
        model = fuse_conv_bn(self.model)
        if args.use_maxpool_2x2:
            use_maxpool_2x2(model)
        if "mobilenet" in args.model:
            prepare_mobilenet(model, quantizer, args.activation)
        # Some designs do not support quantized fc layers
        if not args.quantize_fc:
            quantizer.set_module_name("fc", None)
        if args.residual is not None:
            qspec = QuantizationSpec.from_str(
                f"{args.residual},qs=per_tensor_symmetric"
            )
            qconfig = QuantizationConfig(qspec, None, None, None)
            quantizer.set_object_type(torch.ops.aten.add.Tensor, qconfig)
            quantizer.set_object_type(torch.ops.aten.add_.Tensor, qconfig)
        # A stem ``--conv2d_im2col`` converts is an ordinary GEMM: it keeps
        # the scheme passed in.
        if not args.conv2d_im2col:
            quantize_first_layer_per_tensor(
                quantizer, args.activation, "^conv1$"
            )
        return Program(
            model,
            quantizer,
            {"inference": Stage(model, self.example, host_preprocessing=True)},
            config=self.config,
            model_dtype=model_dtype(self.args),
        )


FAMILY = TorchvisionClassifier
