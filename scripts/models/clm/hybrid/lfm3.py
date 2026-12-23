"""LFM3-1.7B family (``compile_model.py lfm3-1.7b``): the repository's model
code (committed beside its config) with random weights, cut to its first
five layers: short convolutions, full and sliding-window attention."""

from ..clm import CausalLM

LAYERS = 5


class Lfm3(CausalLM):
    CONFIG = "lfm3-1.7b"
    REMOTE_CODE = True

    @staticmethod
    def reduce_config(text_config):
        text_config.num_hidden_layers = LAYERS
        text_config.layer_types = list(text_config.layer_types[:LAYERS])


FAMILY = Lfm3
