"""Nemotron-3-Nano-4B family (``compile_model.py nemotron-3-nano-4b``):
transformers' own Nemotron-H model built from its config with random
weights, cut to one Mamba-2 layer, one MLP layer and one attention layer.
transformers runs Mamba-2 in plain torch when the mamba-ssm kernels are
not installed."""

from ..clm import CausalLM

LAYER_TYPES = ["linear_attention", "mlp", "full_attention"]


class NemotronNano(CausalLM):
    CONFIG = "nemotron-3-nano-4b"

    @staticmethod
    def reduce_config(text_config):
        text_config.num_hidden_layers = len(LAYER_TYPES)
        text_config.layer_types = list(LAYER_TYPES)


FAMILY = NemotronNano
