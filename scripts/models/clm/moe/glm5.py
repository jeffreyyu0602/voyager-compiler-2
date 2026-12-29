"""GLM-5 family (``compile_model.py glm-5``): a causal LM built from its
config with random weights, cut to one dense-MLP layer and one
routed-expert layer, both multi-head latent attention with DeepSeek sparse
attention."""

from ..clm import CausalLM

LAYERS = 2
# The layers before the first routed-expert one.
DENSE_LAYERS = 1
# Routed experts kept: the full 256 make one layer ~11B parameters, too
# large to build in a test; one routing group keeps the top-k valid.
EXPERTS = 8


class Glm5(CausalLM):
    CONFIG = "glm-5"

    @staticmethod
    def reduce_config(text_config):
        text_config.num_hidden_layers = LAYERS
        text_config.first_k_dense_replace = DENSE_LAYERS
        # The config has listed its layers already.
        text_config.mlp_layer_types = ["dense"] * DENSE_LAYERS + ["sparse"] * (
            LAYERS - DENSE_LAYERS
        )
        text_config.n_routed_experts = EXPERTS
        text_config.n_group = 1
        text_config.topk_group = 1


FAMILY = Glm5
