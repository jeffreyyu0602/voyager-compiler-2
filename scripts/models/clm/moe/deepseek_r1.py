"""DeepSeek-R1 family (``compile_model.py deepseek-r1``): transformers' own
DeepSeek-V3 model built from the checkpoint's config with random weights,
cut to one dense-MLP layer and one routed-expert layer of 8 experts, both
multi-head latent attention (MLA)."""

from ..clm import CausalLM

LAYERS = 2
# The layers before the first routed-expert one.
DENSE_LAYERS = 1
# Routed experts kept: the full 256 make one layer ~11B parameters, too
# large to build in a test; one routing group keeps the top-k valid.
EXPERTS = 8


class DeepSeekR1(CausalLM):
    CONFIG = "deepseek-r1"

    @staticmethod
    def reduce_config(text_config):
        text_config.num_hidden_layers = LAYERS
        text_config.first_k_dense_replace = DENSE_LAYERS
        text_config.n_routed_experts = EXPERTS
        text_config.n_group = 1
        text_config.topk_group = 1


FAMILY = DeepSeekR1
