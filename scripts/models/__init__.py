"""The model families ``compile_model.py`` compiles, by model name.

Each family module defines ``FAMILY``, a ``voyager_compiler.driver.Family``.
A module is imported only when its model is named, since families carry
optional dependencies (diffusers, lerobot, mamba-ssm) the others do not
need.
"""

import importlib
import os

from torchvision import models as torchvision_zoo

# The committed configs the families build from (``test/models/configs``).
CONFIGS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "test",
    "models",
    "configs",
)


def config_dir(name):
    """The folder of model ``name``'s committed config."""
    return os.path.join(CONFIGS, name)


# Model name -> family module.  Any ``torchvision.models`` name not listed
# here is the torchvision family.
FAMILIES = {
    "clm": "clm",
    "bert": "bert",
    "mobilebert": "mobilebert",
    "vit": "vit",
    "kernels": "kernels",
    "convnextv2-large": "convnextv2",
    "modernbert-large": "modernbert",
    "sdxl-base-1.0": "sdxl",
    "flux-3-klein": "flux3",
    "gpt-oss-20b": "gpt_oss",
    "gemma-4-e4b": "gemma4",
    "deepseek-r1": "deepseek_r1",
    "glm-5": "glm5",
    "nanowhale-100m": "nanowhale",
    "whisper-large-v3": "whisper",
    "sam3.1": "sam3",
    "smolvla": "smolvla",
    "diffusiongemma-26b-a4b": "diffusiongemma",
    "nemotron-asr-0.6b": "nemotron_asr",
    "qwen3.5-9b": "qwen35",
    "rwkv7-g1l": "rwkv7",
    "lfm3-1.7b": "lfm3",
    "nemotron-3-nano-4b": "nemotron_nano",
}


def family_class(name):
    """The ``Family`` subclass that compiles model ``name``.

    Raises:
        ValueError: No family compiles ``name``.
    """
    if name in FAMILIES:
        module = FAMILIES[name]
    elif name in torchvision_zoo.__dict__:
        module = "torchvision_models"
    else:
        raise ValueError(f"Model {name} not supported")
    return importlib.import_module(f"{__name__}.{module}").FAMILY
