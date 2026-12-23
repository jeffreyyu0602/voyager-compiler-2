"""MobileBERT family (``compile_model.py mobilebert``): a GLUE classifier
compiled from the embedding output, its first ``--num_hidden_layers``
encoder layers, the pooler and the classifier."""

import torch
from dataset import glue
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from voyager_compiler import Program, Stage
from voyager_compiler.cli_args import model_dtype
from voyager_compiler.driver import Family

from .bert import MIN_RANDOM_BATCHES, batches

DEFAULT_MODEL = "google/mobilebert-uncased"


def load_model(args):
    """The classifier ``--model_name_or_path`` names and its tokenizer;
    under ``--random_weights`` random weights and no tokenizer (``None``)."""
    if args.model_name_or_path is None:
        args.model_name_or_path = DEFAULT_MODEL
    if args.random_weights:
        config = AutoConfig.from_pretrained(args.model_name_or_path)
        model = AutoModelForSequenceClassification.from_config(
            config, attn_implementation="eager"
        )
        tokenizer = None
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name_or_path,
            attn_implementation="eager",
        )
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)

    model.eval()
    model.to(model_dtype(args))
    return model, tokenizer


def additive_mask(attention_mask, dtype):
    """The ``[batch, 1, 1, positions]`` mask an encoder layer adds to its
    attention scores: 0 where ``attention_mask`` attends and ``dtype``'s
    lowest value where it pads (transformers' former
    ``get_extended_attention_mask`` for an encoder)."""
    mask = attention_mask[:, None, None, :].to(dtype)
    return (1.0 - mask) * torch.finfo(dtype).min


class MobileBertEncoder(torch.nn.Module):
    """MobileBERT from its embedding output: the first ``layers`` encoder
    layers (all when None), the pooler and the classifier.

    Args:
        model: The ``MobileBertForSequenceClassification``.
        layers: Encoder layers to run, or None for every one.
    """

    def __init__(self, model, layers):
        super().__init__()
        self.mobilebert = model.mobilebert
        self.classifier = model.classifier
        self.layers = layers

    def forward(self, hidden_states, attention_mask):
        for i, layer_module in enumerate(self.mobilebert.encoder.layer):
            hidden_states = layer_module(
                hidden_states,
                attention_mask=attention_mask,
            )
            if self.layers and i + 1 >= self.layers:
                break
        pooled_output = self.mobilebert.pooler(hidden_states)
        return self.classifier(pooled_output)


def evaluate_gm(gm, dataset):
    """Print the compiled ``gm``'s accuracy on the dumped samples."""
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():
        for data_label_pair in tqdm(
            dataset, desc="Evaluating Quantized MobileBERT"
        ):
            label = data_label_pair["labels"]
            logits = gm(
                data_label_pair["embedding_output"],
                data_label_pair["attention_mask"],
            )
            prediction = torch.argmax(logits, dim=-1)
            if prediction == label:
                correct_predictions += 1
            total_samples += 1

    accuracy = correct_predictions / total_samples
    print(f"Quantized MobileBERT Accuracy: {accuracy:.4f}")


class MobileBert(Family):
    """MobileBERT's encoder as one ``Program`` stage, ``"inference"``,
    calibrated on the embeddings of GLUE batches."""

    stages = ("inference",)

    def __init__(self, args, config):
        super().__init__(args, config)
        self.model, self.tokenizer = load_model(args)
        if self.tokenizer is None:
            count = max(MIN_RANDOM_BATCHES, args.calibration_steps)
            samples = glue.random_dataset(self.model.config.vocab_size, count)
            self.eval_dataset = self.train_dataset = samples
        else:
            self.eval_dataset, self.train_dataset = glue.retrieve_dataset(
                self.model, self.tokenizer, args
            )
        if args.evaluate:
            glue.evaluate(self.model, self.eval_dataset, "MobileBERT")
        self.preprocessed = None
        if args.dump_dataset:
            self.preprocessed = glue.dump_dataset(
                args.dataset_output_dir, self.eval_dataset, self.model
            )
        batch = next(iter(batches(self.train_dataset)))
        self.mask = additive_mask(batch["attention_mask"], self.model.dtype)
        self.example = (self._embeddings(batch), self.mask)

    def _embeddings(self, batch):
        return self.model.mobilebert.embeddings(
            input_ids=batch["input_ids"],
            token_type_ids=batch["token_type_ids"],
        )

    def program(self, quantizer, names):
        quantizer.set_module_name("classifier", None)
        encoder = MobileBertEncoder(self.model, self.args.num_hidden_layers)
        return Program(
            encoder,
            quantizer,
            {"inference": Stage(encoder, self.example)},
            config=self.config,
            model_dtype=model_dtype(self.args),
        )

    def calibration(self, names):
        """The embeddings of ``--calibration_steps`` GLUE batches, one per
        round."""
        rounds = []
        for batch in batches(self.train_dataset):
            if len(rounds) == self.args.calibration_steps:
                break
            rounds.append(
                [("inference", (self._embeddings(batch), self.mask), {})]
            )
        return rounds

    def after_compile(self, compiled):
        if self.args.evaluate:
            evaluate_gm(compiled.graphs["inference"], self.preprocessed)


FAMILY = MobileBert
