"""Gemma-4 E4B family (``compile_model.py gemma-4-e4b``): the text decoder
built from its config with random weights, cut to a sliding-window and a
full-attention layer with their own KV caches, then one of each reading
those caches (the shared-KV layers)."""

from ..clm import CausalLM

LAYER_TYPES = ["sliding_attention", "full_attention"] * 2
# The trailing layers that read the caches of earlier layers of their kind.
SHARED_KV_LAYERS = 2


class Gemma4(CausalLM):
    CONFIG = "gemma-4-e4b"

    def __init__(self, args, config):
        super().__init__(args, config)
        # transformers' text model computes each layer type's rotary
        # embedding in the order of a set, which the hash seed decides;
        # sorted, the exported graph is the same under every seed.
        text_model = self.model.model.language_model
        text_model.unique_layer_types = sorted(text_model.unique_layer_types)

    @staticmethod
    def reduce_config(text_config):
        text_config.num_hidden_layers = len(LAYER_TYPES)
        text_config.layer_types = list(LAYER_TYPES)
        text_config.num_kv_shared_layers = SHARED_KV_LAYERS


FAMILY = Gemma4
