"""Vision Transformer family (``compile_model.py vit``): a Hugging Face
``ViTForImageClassification``, or a timm ViT for a ``timm/`` checkpoint."""

from transformers import AutoConfig, ViTForImageClassification
from transformers.utils import logging

from voyager_compiler import Program, Stage
from voyager_compiler.cli_args import model_dtype
from voyager_compiler.codegen import remove_zero_attention_mask

from .image import (
    ImageFamily,
    evaluate,
    fuse_conv_bn,
    quantize_first_layer_per_tensor,
)

logging.set_verbosity_info()
logger = logging.get_logger(__name__)

DEFAULT_MODEL = "google/vit-base-patch16-224"


def is_timm_model(args):
    """Whether the checkpoint is a timm one, loaded through timm itself.

    A ``timm/`` repository holds a timm-native checkpoint: its config names
    a timm architecture and its weights are keyed the timm way, so
    ``ViTForImageClassification`` cannot load it.
    """
    name = args.model_name_or_path
    return name is not None and name.startswith("timm/")


def get_logits(output):
    """timm returns the logits tensor; transformers wraps it in an output."""
    return output.logits if hasattr(output, "logits") else output


def load_model(args):
    """The ViT ``--model_name_or_path`` names, with random weights under
    ``--random_weights``, in eval mode and the compile's dtype."""
    dtype = model_dtype(args)

    if is_timm_model(args):
        # An optional dependency, needed only for a timm checkpoint.
        import timm

        model = timm.create_model(
            args.model_name_or_path.removeprefix("timm/"),
            pretrained=not args.random_weights,
        )
        # The array consumes the attention matmuls individually; timm's
        # fused path exports as one scaled_dot_product_attention node.
        for block in model.blocks:
            block.attn.fused_attn = False
        return model.eval().to(dtype)

    model_name_or_path = args.model_name_or_path or DEFAULT_MODEL
    if args.random_weights:
        config = AutoConfig.from_pretrained(model_name_or_path)
        return ViTForImageClassification._from_config(
            config, attn_implementation="eager", dtype=dtype
        ).eval()
    return ViTForImageClassification.from_pretrained(
        model_name_or_path,
        attn_implementation="eager",
        dtype=dtype,
    )


class ViT(ImageFamily):
    """A Vision Transformer, with its all-zero attention mask removed."""

    PREPROCESSING = "vit"

    def load(self):
        return load_model(self.args)

    def evaluate(self, model, dataset):
        evaluate(model, dataset, "Vit", get_logits)

    def program(self, quantizer, names):
        args = self.args
        model = fuse_conv_bn(self.model)
        timm_model = is_timm_model(args)
        quantizer.set_module_name("head" if timm_model else "classifier", None)
        # A stem ``--conv2d_im2col`` converts is an ordinary GEMM: it keeps
        # the scheme passed in.
        if not args.conv2d_im2col:
            quantize_first_layer_per_tensor(
                quantizer,
                args.activation,
                (
                    "^patch_embed.proj$"
                    if timm_model
                    else "^vit.embeddings.patch_embeddings.projection$"
                ),
            )

        def rewrite(graph, name):
            remove_zero_attention_mask(graph, self.example)

        return Program(
            model,
            quantizer,
            {"inference": Stage(model, self.example, host_preprocessing=True)},
            rewrite=rewrite,
            config=self.config,
            model_dtype=model_dtype(self.args),
        )


FAMILY = ViT
