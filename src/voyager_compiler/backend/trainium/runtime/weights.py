"""Which file of a Hugging Face checkpoint holds each of its tensors.

Shared by ``trace.py`` and ``run.py``, which run by path in the Neuron SDK
env and import it as the module beside them.
"""

import json
import os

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
