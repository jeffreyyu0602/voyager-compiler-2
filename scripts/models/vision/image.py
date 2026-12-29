"""What the image-classification families (torchvision, ViT) share: the
conv-BN fusion, the first layer quantized per tensor under a microscaling
scheme, and ImageNet calibration, dumping and evaluation."""

from functools import partial

import torch
from dataset import imagenet
from tqdm import tqdm

from voyager_compiler import (
    DerivedQuantizationSpec,
    QuantizationConfig,
    QuantizationSpec,
    derive_bias_qparams_fn,
    get_conv_bn_layers,
)
from voyager_compiler.cli_args import model_dtype
from voyager_compiler.driver import Family
from voyager_compiler.quantization import TRAINING, CodebookDtype

# Images ``--dump_dataset`` and ``--evaluate`` run over.
EVALUATION_IMAGES = 1000
# Images fetched for calibration alone, at least: one per step.
MIN_CALIBRATION_IMAGES = 10
# The shape of one ImageNet image as the models take it.
IMAGE_SHAPE = (1, 3, 224, 224)


def fuse_conv_bn(model):
    """``model`` with every conv followed by a batch norm fused into one
    conv, in place."""
    modules_to_fuse = get_conv_bn_layers(model)
    if modules_to_fuse:
        model = torch.ao.quantization.fuse_modules(
            model, modules_to_fuse, inplace=True
        )
    return model


def quantize_first_layer_per_tensor(quantizer, activation, module_name):
    """Under a microscaling ``activation`` spec, quantize the module
    ``module_name`` (a ``set_module_name`` pattern) per tensor instead: its
    activation and weight in the spec's element dtype, its bias derived
    from their scales.  A lookup table's layer takes its entry dtype, and
    stays unquantized when the entries keep the model's.  Any other spec
    leaves ``quantizer`` as it is."""
    if activation is None or "microscaling" not in activation:
        return
    dtype = activation.split(",")[0]
    if (codebook := CodebookDtype.parse(dtype)) is not None:
        dtype = None if codebook.entry is None else codebook.entry.name
    qconfig = None
    if dtype is not None:
        qspec = QuantizationSpec.from_str(f"{dtype},qs=per_tensor_symmetric")
        bias_qspec = DerivedQuantizationSpec(
            derived_from=None,
            derive_qparams_fn=derive_bias_qparams_fn,
            dtype=None,
        )
        qconfig = QuantizationConfig(qspec, None, qspec, bias_qspec)
    quantizer.set_module_name(module_name, qconfig)


def random_images(count):
    """``count`` random images of ImageNet's shape, labelled 0."""
    return [
        {"image": torch.randn(IMAGE_SHAPE), "label": 0} for _ in range(count)
    ]


def evaluate(model, dataset, label, logits=lambda output: output):
    """Print ``model``'s top-1 accuracy on ``dataset``'s images, as
    ``label``.  ``logits`` picks the logits out of the model's output."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():
        for image_label_pair in tqdm(dataset, desc=f"Evaluating {label}"):
            image = image_label_pair["image"].to(device)
            prediction = torch.argmax(logits(model(image)), dim=-1)
            if prediction.item() == image_label_pair["label"]:
                correct_predictions += 1
            total_samples += 1

    accuracy = correct_predictions / total_samples if total_samples > 0 else 0.0
    print(f"{label} Accuracy: {accuracy:.4f}")


class ImageFamily(Family):
    """An ImageNet classifier: one stage, ``"inference"``, calibrated on
    ImageNet images, whose input preprocessing the host runs; or one training
    step on an image and its label, for a family that trains.

    A subclass loads the model (``load``), names the transforms its images
    take (``PREPROCESSING``) and builds its ``Program`` (``program``) over
    ``example``, the inputs the graph is exported and compiled for, its
    stage taking ``host_preprocessing``.
    """

    stages = ("inference",)
    # ``imagenet.get_transforms``' name for the images' preprocessing.
    PREPROCESSING = None

    def __init__(self, args, config):
        super().__init__(args, config)
        self.dtype = model_dtype(args)
        self.model = self.load()
        if args.random_weights:
            self.images = random_images(
                max(MIN_CALIBRATION_IMAGES, args.calibration_steps)
            )
        elif args.dump_dataset or args.evaluate:
            self.images = imagenet.retrieve_dataset(
                EVALUATION_IMAGES, self.PREPROCESSING
            )
        else:
            # Calibration reads one image per step.
            self.images = imagenet.retrieve_dataset(
                max(MIN_CALIBRATION_IMAGES, args.calibration_steps),
                self.PREPROCESSING,
            )
        if args.evaluate:
            self.evaluate(self.model, self.images)
        self.example = self.inputs(0)

    def load(self):
        """The eager model, in eval mode and the compile's dtype."""
        raise NotImplementedError

    def evaluate(self, model, dataset):
        """Print ``model``'s accuracy on ``dataset``."""
        evaluate(model, dataset, type(self.model).__name__)

    def inputs(self, index):
        """Image ``index``, for a training step with its label."""
        sample = self.images[index]
        image = sample["image"].to(self.dtype)
        if self.args.stage != TRAINING:
            return (image,)
        return image, torch.tensor([sample["label"]])

    def calibration(self, names):
        """One image per round, ``--calibration_steps`` of them."""
        (name,) = names
        return [
            [(name, self.inputs(i), {})]
            for i in range(self.args.calibration_steps)
        ]

    def after_compile(self, compiled):
        args = self.args
        if not (args.dump_dataset or args.evaluate):
            return
        graph = compiled.graphs["inference"]
        preprocess = partial(compiled.program.preprocess, "inference")
        input_name = next(
            n.name for n in graph.graph.nodes if n.op == "placeholder"
        )
        if args.dump_dataset:
            preprocessed = imagenet.dump_imagenet(
                args.dataset_output_dir,
                self.images,
                input_name,
                preprocess,
                self.dtype,
            )
        else:
            preprocessed = [
                {
                    "image": preprocess(sample["image"]).to(self.dtype),
                    "label": sample["label"],
                }
                for sample in self.images
            ]
        if args.evaluate:
            self.evaluate(graph, preprocessed)
