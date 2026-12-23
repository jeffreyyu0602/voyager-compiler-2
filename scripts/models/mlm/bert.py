"""BERT family (``compile_model.py bert``): a GLUE sequence classifier,
embeddings to classifier, compiled for inference or, under ``--stage
training``, as one training step."""

import torch
from dataset import glue
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    default_data_collator,
)

from voyager_compiler import Program, Stage
from voyager_compiler.cli_args import model_dtype
from voyager_compiler.driver import Family
from voyager_compiler.quantization import TRAINING

DEFAULT_MODEL = "bert-base-uncased"
# Random batches ``--random_weights`` calibrates on, at least.
MIN_RANDOM_BATCHES = 1


def load_model(args):
    """The classifier ``--model_name_or_path`` names, its first
    ``--num_hidden_layers`` layers when given, and its tokenizer; under
    ``--random_weights`` random weights and no tokenizer (``None``)."""
    if args.model_name_or_path is None:
        args.model_name_or_path = DEFAULT_MODEL

    layers = args.num_hidden_layers
    overrides = {"num_hidden_layers": layers} if layers else {}
    if args.random_weights:
        config = AutoConfig.from_pretrained(
            args.model_name_or_path, **overrides
        )
        model = AutoModelForSequenceClassification.from_config(
            config, attn_implementation="eager"
        )
        tokenizer = None
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name_or_path, attn_implementation="eager", **overrides
        )
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)

    model.eval()
    model.to(model_dtype(args))
    return model, tokenizer


def glue_datasets(model, tokenizer, args):
    """``(eval, train)`` GLUE datasets of ``--task_name``; random token
    batches of the same shape when there is no tokenizer."""
    if tokenizer is None:
        count = max(MIN_RANDOM_BATCHES, args.calibration_steps)
        samples = glue.random_dataset(model.config.vocab_size, count)
        return samples, samples
    return glue.retrieve_dataset(model, tokenizer, args)


def batches(dataset):
    """``dataset``'s samples as batches of one."""
    return DataLoader(dataset, collate_fn=default_data_collator, batch_size=1)


def model_inputs(batch):
    """The model's inputs in ``batch``, labels left out."""
    return {k: v for k, v in batch.items() if k != "labels"}


def evaluate_gm(gm, dataset):
    """Print the compiled ``gm``'s accuracy on ``dataset``'s batches."""
    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():
        for batch in tqdm(dataset, desc="Evaluating Quantized BERT"):
            label = batch["labels"]
            outputs = gm(**model_inputs(batch))
            logits = (
                outputs["logits"] if isinstance(outputs, dict) else outputs[0]
            )
            prediction = torch.argmax(logits, dim=-1)
            if prediction == label:
                correct_predictions += 1
            total_samples += 1

    print(f"Quantized BERT Accuracy: {correct_predictions / total_samples:.4f}")


class Bert(Family):
    """A BERT GLUE classifier as one ``Program``: its inference stage,
    ``"inference"``, or under ``--stage training`` one training step.  The
    pooler and classifier stay unquantized."""

    stages = ("inference",)
    trains = True

    def __init__(self, args, config):
        super().__init__(args, config)
        self.model, self.tokenizer = load_model(args)
        self.eval_dataset, self.train_dataset = glue_datasets(
            self.model, self.tokenizer, args
        )
        if args.evaluate:
            glue.evaluate(self.model, self.eval_dataset, "BERT")
        self.preprocessed = None
        if args.dump_dataset:
            self.preprocessed = glue.dump_dataset(
                args.dataset_output_dir, self.eval_dataset, self.model
            )
        # A GLUE batch, the training graphs' with its labels.
        self.batch = next(iter(batches(self.train_dataset)))

    def program(self, quantizer, names):
        quantizer.set_module_name("pooler", None)
        quantizer.set_module_name("classifier", None)
        if names == (TRAINING,):
            return Program(
                self.model,
                quantizer,
                {},
                training=Stage(self.model, kwargs=self.batch),
                config=self.config,
                model_dtype=model_dtype(self.args),
                backward_override=self.args.backward_override,
            )
        return Program(
            self.model,
            quantizer,
            {"inference": Stage(self.model, kwargs=model_inputs(self.batch))},
            config=self.config,
            model_dtype=model_dtype(self.args),
        )

    def calibration(self, names):
        """``--calibration_steps`` GLUE batches, one per round: through the
        inference stage, or for training the first batch's training step."""
        steps = self.args.calibration_steps
        if names == (TRAINING,):
            return [[(TRAINING, (), self.batch)]] * steps
        rounds = []
        for batch in batches(self.train_dataset):
            if len(rounds) == steps:
                break
            rounds.append([("inference", (), model_inputs(batch))])
        return rounds

    def after_compile(self, compiled):
        if self.args.evaluate:
            evaluate_gm(compiled.graphs["inference"], self.preprocessed)


FAMILY = Bert
