"""nanowhale-100m family (``compile_model.py nanowhale-100m``): transformers'
own DeepSeek-V4 model on the nanowhale config with random weights, all
eight layers."""

from ..clm import CausalLM


class Nanowhale(CausalLM):
    CONFIG = "nanowhale-100m"


FAMILY = Nanowhale
