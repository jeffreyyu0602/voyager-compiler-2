"""The model families ``compile_model.py`` compiles, by model name.

The family modules are in one folder per kind of model (``clm``, ``mlm``,
``vision``, ``diffusion``, ``speech``, ``vla``, ``wam``); ``built.py`` is what
the families built from committed configs share.  Each family module defines
``FAMILY``, a ``voyager_compiler.driver.Family``.  A module is imported only
when its model is named, since families carry optional dependencies
(diffusers, lerobot, mamba-ssm, alpamayo2-edge) the others do not need.
"""

import importlib
import os

from torchvision import models as torchvision_zoo

# The committed configs the families build from, one folder per model.
CONFIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs")


def config_dir(name):
    """The folder of model ``name``'s committed config."""
    return os.path.join(CONFIGS, name)


# Model name -> family module.  Any ``torchvision.models`` name not listed
# here is the torchvision family.
FAMILIES = {
    # LLMs, generic: any Hugging Face causal LM.
    "clm": "clm.clm",
    # LLMs, dense.
    "gemma-4-e4b": "clm.dense.gemma4",
    # LLMs, MoE.
    "gpt-oss-20b": "clm.moe.gpt_oss",
    "deepseek-r1": "clm.moe.deepseek_r1",
    "glm-5": "clm.moe.glm5",
    "nanowhale-100m": "clm.moe.nanowhale",
    # LLMs, hybrid.
    "qwen3.5-9b": "clm.hybrid.qwen35",
    "rwkv7-g1l": "clm.hybrid.rwkv7",
    "lfm3-1.7b": "clm.hybrid.lfm3",
    "nemotron-3-nano-4b": "clm.hybrid.nemotron_nano",
    # Masked LMs.
    "bert": "mlm.bert",
    "mobilebert": "mlm.mobilebert",
    "modernbert-large": "mlm.modernbert",
    # Image classification.
    "convnextv2-large": "vision.convnextv2",
    "vit": "vision.vit",
    # Segmentation.
    "sam3": "vision.sam3",
    # Diffusion.
    "sdxl-base-1.0": "diffusion.sdxl",
    "flux-3-klein": "diffusion.flux3",
    "diffusiongemma-26b-a4b": "diffusion.diffusiongemma",
    # Speech recognition.
    "whisper-large-v3": "speech.whisper",
    "nemotron-asr-0.6b": "speech.nemotron_asr",
    # Vision-language-action.
    "smolvla": "vla.smolvla",
    "pi0": "vla.pi0",
    "pi0.5": "vla.pi05",
    "gr00t-n1.7": "vla.groot",
    "molmoact2": "vla.molmoact2",
    "openvla-7b": "vla.openvla",
    "alpamayo": "vla.alpamayo",
    # World action models.
    "cosmos3-nano": "wam.cosmos3",
    "flux-3-action": "wam.flux3_action",
    "praxis-1": "wam.praxis1",
    "dreamzero": "wam.dreamzero",
    # The kernels of earlier papers' benchmarks.
    "kernels": "kernels",
}


def family_class(name):
    """The ``Family`` subclass that compiles model ``name``.

    Raises:
        ValueError: No family compiles ``name``.
        ImportError: A package that the family needs is missing or has another
            version than ``pyproject.toml`` pins.
    """
    if name in FAMILIES:
        module = FAMILIES[name]
    elif name in torchvision_zoo.__dict__:
        module = "vision.torchvision_models"
    else:
        raise ValueError(f"Model {name} not supported")
    try:
        return importlib.import_module(f"{__name__}.{module}").FAMILY
    except ImportError as error:
        raise ImportError(
            f"{name} needs {error.name}, which is missing or of another "
            "version. `pip install -e .` installs what pyproject.toml pins; "
            "its extras (mamba, alpamayo, dreamzero) have the code of single "
            "models."
        ) from error
