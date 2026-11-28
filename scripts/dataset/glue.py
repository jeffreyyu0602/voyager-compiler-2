import os

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    BertPreTrainedModel,
    MobileBertPreTrainedModel,
    default_data_collator,
)

# The tokens of every GLUE sample, padded or truncated.
MAX_LENGTH = 128

task_to_keys = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}


def retrieve_dataset(model, tokenizer, args):
    raw_datasets = load_dataset("glue", args.task_name)

    sentence1_key, sentence2_key = task_to_keys[args.task_name]

    def preprocess_function(examples):
        # Tokenize the texts
        texts = (
            (examples[sentence1_key],)
            if sentence2_key is None
            else (examples[sentence1_key], examples[sentence2_key])
        )
        result = tokenizer(
            *texts, padding="max_length", max_length=MAX_LENGTH, truncation=True
        )
        result["labels"] = examples["label"]
        return result

    processed_datasets = raw_datasets.map(
        preprocess_function,
        batched=True,
        remove_columns=raw_datasets["train"].column_names,
        desc="Running tokenizer on dataset",
    )

    eval_dataset = processed_datasets["validation"]
    train_dataset = processed_datasets["train"]
    return eval_dataset, train_dataset


def random_dataset(vocab_size, count):
    """``count`` samples of random tokens, as ``retrieve_dataset``'s are
    shaped: ``MAX_LENGTH`` token ids, one segment, no padding, label 0."""
    generator = torch.Generator().manual_seed(0)
    return [
        {
            "input_ids": torch.randint(
                0, vocab_size, (MAX_LENGTH,), generator=generator
            ),
            "token_type_ids": torch.zeros(MAX_LENGTH, dtype=torch.long),
            "attention_mask": torch.ones(MAX_LENGTH, dtype=torch.long),
            "labels": 0,
        }
        for _ in range(count)
    ]


def evaluate(model, dataset, label):
    """Print the eager ``model``'s accuracy on ``dataset``, as ``label``."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    dataloader = DataLoader(
        dataset, collate_fn=default_data_collator, batch_size=1
    )

    correct_predictions = 0
    total_samples = 0

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Evaluating {label}"):
            inputs = {
                k: v.to(device)
                for k, v in batch.items()
                if isinstance(v, torch.Tensor)
            }
            outputs = model(**inputs)
            prediction = torch.argmax(outputs.logits, dim=-1)
            correct_predictions += (prediction == inputs["labels"]).sum().item()
            total_samples += inputs["labels"].size(0)

    print(f"{label} Accuracy: {correct_predictions / total_samples:.4f}")


def dump_dataset(output_dir, dataset, model):
    """Write each sample of ``dataset`` as the compiled graph's inputs under
    ``output_dir/<step>_<label>/`` and return them: a BERT graph takes the
    token ids, token type ids and attention mask themselves; a MobileBERT
    graph starts at the embedding output and takes the additive mask."""
    eval_dataloader = DataLoader(
        dataset, collate_fn=default_data_collator, batch_size=1
    )

    if isinstance(model, MobileBertPreTrainedModel):
        embeddings = model.mobilebert.embeddings
    elif isinstance(model, BertPreTrainedModel):
        embeddings = None
    else:
        raise ValueError("Model not supported")

    preprocessed_dataset = []

    for step, batch in enumerate(tqdm(eval_dataloader, desc="Dumping dataset")):
        label = int(batch["labels"].item())
        folder = os.path.join(output_dir, f"{step}_{label}")
        os.makedirs(folder, exist_ok=True)
        if embeddings is None:
            preprocessed_dataset.append(batch)
            for name, tensor in batch.items():
                if name != "labels":
                    tensor.float().numpy().tofile(
                        os.path.join(folder, f"{name}.bin")
                    )
            continue
        embedding_output = embeddings(
            input_ids=batch["input_ids"], token_type_ids=batch["token_type_ids"]
        )
        attention_mask = (1.0 - batch["attention_mask"]) * torch.finfo(
            torch.float
        ).min

        preprocessed_dataset.append(
            {
                "embedding_output": embedding_output,
                "attention_mask": attention_mask,
                "labels": batch["labels"],
            }
        )
        embedding_output.float().numpy().tofile(
            os.path.join(folder, "hidden_states.bin")
        )
        attention_mask.float().numpy().tofile(
            os.path.join(folder, "attention_mask.bin")
        )

    return preprocessed_dataset
