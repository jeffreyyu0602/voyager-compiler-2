"""RWKV7-G1l family (``compile_model.py rwkv7-g1l``): the repository's model
code (committed beside its config) with random weights, cut to two blocks
(block 0 is built differently from the rest), compiled as the prompt's
prefill and the decode step after it.

Each block's recurrent state (the attention and feed-forward token shifts
and the WKV state) is a buffer: the prefill starts from none and writes
the state the prompt leaves; the decode step reads it and writes the next.
"""

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from voyager_compiler import Stage

from ...built import BuiltFamily, seeded, store

LAYERS = 2
# Each block's states, in the order the model's state holder reads them.
STATE_NAMES = ("att_shift", "ffn_shift", "wkv")


class BlockStates:
    """The recurrent state of every block as the blocks read and write it
    (the repository's ``Rwkv7Cache`` interface): read from the buffers of
    ``holder``, or empty at a sequence start; written back to them."""

    def __init__(self, holder, fresh):
        self.holder = holder
        self.fresh = fresh

    def read(self, layer_idx):
        if self.fresh:
            return None, None, None
        return tuple(
            getattr(self.holder, f"{name}_{layer_idx}") for name in STATE_NAMES
        )

    def write(self, layer_idx, att_shift, ffn_shift, wkv):
        for name, value in zip(STATE_NAMES, (att_shift, ffn_shift, wkv)):
            store(getattr(self.holder, f"{name}_{layer_idx}"), value)


class Rwkv7States(nn.Module):
    """The model and every block's state as a buffer, shaped as a prompt
    leaves it.

    Args:
        model: The repository's ``Rwkv7ForCausalLM``.
        prompt: Token ids whose prefill sizes the states.
    """

    def __init__(self, model, prompt):
        super().__init__()
        self.model = model
        sizing = _Recorder()
        with torch.no_grad():
            model(input_ids=prompt, state=sizing, use_cache=True)
        for index, states in sorted(sizing.states.items()):
            for name, state in zip(STATE_NAMES, states):
                self.register_buffer(
                    f"{name}_{index}", torch.zeros_like(state), False
                )

    def run(self, input_ids, fresh):
        """The last position's logits; the states are read from the
        buffers unless ``fresh``, and written back."""
        return self.model(
            input_ids=input_ids,
            state=BlockStates(self, fresh),
            use_cache=True,
            logits_to_keep=1,
        ).logits


class _Recorder:
    """A state holder that starts empty and keeps what each block writes."""

    def __init__(self):
        self.states = {}

    def read(self, layer_idx):
        return None, None, None

    def write(self, layer_idx, *states):
        self.states[layer_idx] = states


class Prefill(nn.Module):
    """The prompt from an empty state.  ``cache_position``, the prompt's
    positions, is taken for ``Generator``'s stage contract: the state holds
    no positions."""

    def __init__(self, holder):
        super().__init__()
        self.holder = holder

    def forward(self, input_ids, cache_position):
        return self.holder.run(input_ids, fresh=True)


class Decode(nn.Module):
    """The tokens after the stored state.  ``cache_position`` is taken for
    ``Generator``'s stage contract, as ``Prefill``'s is."""

    def __init__(self, holder):
        super().__init__()
        self.holder = holder

    def forward(self, input_ids, cache_position):
        return self.holder.run(input_ids, fresh=False)


class Rwkv7(BuiltFamily):
    """RWKV-7's prefill and decode step over its block states."""

    CONFIG = "rwkv7-g1l"
    stages = ("prefill", "decode")

    def build(self):
        config = AutoConfig.from_pretrained(
            self.name_or_path, trust_remote_code=True
        )
        config.num_hidden_layers = LAYERS
        model = AutoModelForCausalLM.from_config(
            config,
            dtype=self.dtype,
            attn_implementation=self.args.attn_implementation,
            trust_remote_code=True,
        ).eval()
        length = self.args.context_length
        ids = torch.randint(
            0, config.vocab_size, (1, length + 1), generator=seeded()
        )
        holder = Rwkv7States(model, ids[:, :length])
        return holder, {
            "prefill": Stage(
                Prefill(holder),
                kwargs={
                    "input_ids": ids[:, :length],
                    "cache_position": torch.arange(length),
                },
            ),
            "decode": Stage(
                Decode(holder),
                kwargs={
                    "input_ids": ids[:, length:],
                    "cache_position": torch.tensor([length]),
                },
            ),
        }


FAMILY = Rwkv7
