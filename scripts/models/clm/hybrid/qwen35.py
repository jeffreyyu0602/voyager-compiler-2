"""Qwen3.5-9B family (``compile_model.py qwen3.5-9b``): the text decoder
built from its config with random weights, cut to one period of its
layers, three Gated DeltaNet (linear-attention) layers and one
full-attention layer."""

from ..clm import CausalLM

LAYERS = 4


class Qwen35(CausalLM):
    CONFIG = "qwen3.5-9b"

    @staticmethod
    def reduce_config(text_config):
        text_config.num_hidden_layers = LAYERS
        text_config.layer_types = list(text_config.layer_types[:LAYERS])


FAMILY = Qwen35
