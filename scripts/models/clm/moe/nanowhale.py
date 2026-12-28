"""nanowhale-100m family (``compile_model.py nanowhale-100m``): transformers'
own DeepSeek-V4 model on the nanowhale config with random weights, all
eight layers.  The config's ``swiglu_limit`` of 0 means no limit in the
checkpoint's own code, but transformers clamps to it, which leaves only zeros.
"""

from functools import partial

from transformers.models.deepseek_v4.modeling_deepseek_v4 import (
    DeepseekV4Experts,
    DeepseekV4MLP,
)

from ..clm import CausalLM


def _unlimited_mlp(mlp, x):
    """``DeepseekV4MLP.forward`` without its clamps."""
    return mlp.down_proj(mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x))


def _unlimited_gate(experts, gate_up):
    """``DeepseekV4Experts._apply_gate`` without its clamps."""
    gate, up = gate_up.chunk(2, dim=-1)
    return experts.act_fn(gate) * up


class Nanowhale(CausalLM):
    CONFIG = "nanowhale-100m"

    def __init__(self, args, config):
        super().__init__(args, config)
        for module in self.model.modules():
            if isinstance(module, DeepseekV4MLP):
                module.forward = partial(_unlimited_mlp, module)
            elif isinstance(module, DeepseekV4Experts):
                module._apply_gate = partial(_unlimited_gate, module)


FAMILY = Nanowhale
