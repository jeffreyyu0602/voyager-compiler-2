"""The tensors of a Hugging Face checkpoint, and the weights made of them.

Shared by ``trace.py`` and ``run.py``, which run by path in the Neuron SDK
env and import it as the module beside them.
"""

import json
import os

import torch
from safetensors import safe_open

# A sharded checkpoint's map of tensor names to files.
INDEX_FILE = "model.safetensors.index.json"
# An unsharded checkpoint's one file, with no index.
SINGLE_FILE = "model.safetensors"


def weight_files(path):
    """The file of the checkpoint at ``path`` (a snapshot folder) holding
    each tensor, ``{key: file name}``: its index's map, or, for an
    unsharded checkpoint, every key of its one file."""
    index = os.path.join(path, INDEX_FILE)
    if os.path.exists(index):
        with open(index) as f:
            return json.load(f)["weight_map"]
    with safe_open(os.path.join(path, SINGLE_FILE), "pt") as f:
        return dict.fromkeys(f.keys(), SINGLE_FILE)


def checkpoint_reader(path):
    """A function that gives a tensor of the checkpoint at ``path``, by its
    key, as rows (``as_rows``)."""
    files = weight_files(path)

    def read(key):
        with safe_open(os.path.join(path, files[key]), "pt") as f:
            return as_rows(f.get_tensor(key))

    return read


def as_rows(tensor):
    """``tensor`` as a matrix; one with a single dim is one row."""
    return tensor.reshape(tensor.shape[0] if tensor.dim() > 1 else 1, -1)


def assemble(source, read):
    """The weight that ``source`` describes: its ``runs``, each the rows
    ``start:stop:step`` of a tensor that ``read`` gives, one below another,
    ``transposed`` if it says so, in its ``shape``."""
    tensors = {key: read(key) for key in {run[0] for run in source["runs"]}}
    rows = [
        tensors[key][start:stop:step]
        for key, start, stop, step in source["runs"]
    ]
    value = torch.cat(rows)
    value = value.T if source["transposed"] else value
    return value.reshape(source["shape"]).contiguous()
