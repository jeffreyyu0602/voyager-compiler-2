"""ModernBERT-large family (``compile_model.py modernbert-large``): one
masked-LM forward over a padded 1024-token input, built from its config
with one global and two sliding-window layers."""

import torch
from transformers import AutoConfig, AutoModelForMaskedLM

from voyager_compiler import Stage

from ..built import BuiltFamily, seeded

# Layer 0 attends globally, layers 1-2 a sliding window; the pattern
# repeats every three layers.
LAYERS = 3
# 1024 positions, 768 of them text and the rest padding.
SEQUENCE_LENGTH = 1024
REAL_TOKENS = 768


class ModernBert(BuiltFamily):
    """ModernBERT-large's masked-LM head over random tokens."""

    CONFIG = "modernbert-large"
    stages = ("inference",)

    def build(self):
        config = AutoConfig.from_pretrained(self.name_or_path)
        config.num_hidden_layers = LAYERS
        if getattr(config, "layer_types", None):
            config.layer_types = config.layer_types[:LAYERS]
        model = AutoModelForMaskedLM.from_config(
            config,
            dtype=self.dtype,
            attn_implementation=self.args.attn_implementation,
        ).eval()
        ids = torch.randint(
            0, config.vocab_size, (1, SEQUENCE_LENGTH), generator=seeded()
        )
        mask = torch.zeros(1, SEQUENCE_LENGTH, dtype=torch.long)
        mask[:, :REAL_TOKENS] = 1
        ids[:, REAL_TOKENS:] = config.pad_token_id
        inputs = {"input_ids": ids, "attention_mask": mask}
        return model, {"inference": Stage(model, kwargs=inputs)}


FAMILY = ModernBert
