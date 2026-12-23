"""gpt-oss-20b family (``compile_model.py gpt-oss-20b``): a causal LM built
from its config with random weights, cut to one sliding-window layer and
one full-attention layer (the pair every later layer repeats)."""

from ..clm import CausalLM

LAYERS = 2
# Experts kept of the checkpoint's 32, to keep the test small.
EXPERTS = 8


class GptOss(CausalLM):
    CONFIG = "gpt-oss-20b"

    @staticmethod
    def reduce_config(text_config):
        text_config.num_hidden_layers = LAYERS
        text_config.layer_types = list(text_config.layer_types[:LAYERS])
        text_config.num_local_experts = EXPERTS


FAMILY = GptOss
