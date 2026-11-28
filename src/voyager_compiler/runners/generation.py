"""Token generation over a ``Program``: the stages of a causal LM and the
loop that runs them.

``causal_lm_stages`` builds a Hugging Face causal LM's ``"decode"`` and
``"prefill"`` stages over one static cache held as buffers; ``Generator``
runs a program's prefill and decode stages greedily, and owns everything
generation needs at run time: the state reset at a sequence start, the
prefill lowered once per prompt length, the fold of a split KV cache and
the decode step replayed as a CUDA graph.
"""

import logging
import time
from contextlib import nullcontext
from typing import Dict
from unittest.mock import patch

import torch
from torch import nn
from transformers import masking_utils
from transformers.cache_utils import (
    StaticCache,
    StaticIndexedLayer,
    StaticLayer,
    StaticSlidingWindowLayer,
)

from voyager_compiler.codegen import empty_cache_fills, move_folds_out
from voyager_compiler.export_utils import export_model
from voyager_compiler.pipeline import lower, lower_graph
from voyager_compiler.quantization import Program, Stage, freeze_cache_reads
from voyager_compiler.shape_prop import fetch_attr

logger = logging.getLogger(__name__)

# The prefill takes prompts of any multiple of this many tokens: the
# microscaling block along the sequence axis.
SEQ_BLOCK = 64
# The buffer name of a cache layer's tensor attribute, where it is not the
# attribute's own: the names the compiler's KV-cache passes and reports know.
_BUFFER_NAMES = {"keys": "key_cache", "values": "value_cache"}
# A cache layer attribute ending so holds the positions written so far.
_LENGTH_SUFFIX = "cumulative_length"
# How many decode steps run before one is captured as a CUDA graph.
_CAPTURE_WARMUP = 3
# Prompts between two timing log lines.
_LOG_EVERY = 20


class _PromptLayer(StaticLayer):
    """A static cache layer taking a prompt written from position 0: the
    write lands in the cache at the positions ``0 .. length``, but the
    attention reads the fresh keys and values, so the mask spans the prompt
    alone -- its causal one, or a sliding layer's window over it -- and, as
    the layer is not compileable, sdpa may run ``is_causal`` without a
    plain causal mask.

    Args:
        layer: The initialized layer whose tensors this one shares.
    """

    is_compileable = False

    def __init__(self, layer: StaticLayer) -> None:
        super().__init__(layer.max_cache_len)
        vars(self).update(vars(layer))

    def update(self, key_states, value_states, *args, **kwargs):
        length = key_states.shape[-2]
        positions = torch.arange(length, device=self.device)
        self.cumulative_length.add_(length)
        self.keys.index_copy_(2, positions, key_states)
        self.values.index_copy_(2, positions, value_states)
        return key_states, value_states

    def get_mask_sizes(self, query_length):
        return query_length, 0


class _PromptIndexedLayer(_PromptLayer, StaticIndexedLayer):
    """A ``_PromptLayer`` over a sparse-attention (DSA) cache layer, which
    also caches its indexer's keys: those too land in the cache at the
    positions ``0 .. length``, and the indexer scores the fresh ones.

    Args:
        layer: The initialized layer whose tensors this one shares.
    """

    def update_indexer(self, indexer_key_states, *args, **kwargs):
        length = indexer_key_states.shape[1]
        positions = torch.arange(length, device=self.indexer_device)
        self.indexer_cumulative_length.add_(length)
        self.indexer_keys.index_copy_(1, positions, indexer_key_states)
        return indexer_key_states


# The prompt layer of each static cache layer type a prompt attends through.
_PROMPT_LAYERS = {
    StaticLayer: _PromptLayer,
    StaticIndexedLayer: _PromptIndexedLayer,
}


def _skip_prompt_mask(
    padding_mask, query_length, kv_length, query_offset, kv_offset, window=None
):
    """``masking_utils._ignore_causal_mask_sdpa`` for a prompt attending
    its own keys and values: no causal mask, so sdpa runs ``is_causal``;
    a layer attending through a sliding window or a chunk (``window``)
    keeps its mask.  transformers refuses the skip whenever it traces.  The
    query and key offsets are taken for that function's signature only."""
    return query_length == kv_length and window is None


def _cache_tensors(cache: StaticCache) -> Dict[str, torch.Tensor]:
    """Every tensor the layers of ``cache`` hold, by buffer name: layer
    ``i``'s keys ``key_cache_<i>``, values ``value_cache_<i>``, any other
    attribute ``<attribute>_<i>``, and a state of several indices
    ``<attribute>_<i>_<index>``.

    Raises:
        NotImplementedError: A layer holds tensors in a list or tuple.
    """
    tensors = {}
    for index, layer in enumerate(cache.layers):
        for attribute, value in vars(layer).items():
            name = f"{_BUFFER_NAMES.get(attribute, attribute)}_{index}"
            if isinstance(value, torch.Tensor):
                tensors[name] = value
            elif isinstance(value, dict):
                held = {k: v for k, v in value.items() if v is not None}
                for key, tensor in held.items():
                    if isinstance(tensor, torch.Tensor):
                        suffix = f"_{key}" if len(value) > 1 else ""
                        tensors[name + suffix] = tensor
            elif isinstance(value, (list, tuple)) and any(
                isinstance(item, torch.Tensor) for item in value
            ):
                raise NotImplementedError(
                    f"{type(layer).__name__}.{attribute} holds tensors in a "
                    f"{type(value).__name__}, which no stage buffer names"
                )
    return tensors


class _CachedLM(nn.Module):
    """A causal LM over static cache tensors held as this module's buffers,
    returning the logits of the last ``logits_to_keep`` positions, every
    position's for 0.

    Args:
        model: The causal LM.
        cache: The static cache, every layer initialized.
        prompt: Take a prompt written from position 0, from an empty state:
            a recurrent layer starts afresh, and the attention reads the
            prompt's own keys and values (a ``_PROMPT_LAYERS`` layer).
            Otherwise the tokens continue the state at their positions.
        logits_to_keep: As Hugging Face's argument of that name.
    """

    def __init__(self, model, cache, prompt, logits_to_keep):
        super().__init__()
        self.model = model
        self.prompt = prompt
        self.logits_to_keep = logits_to_keep
        layers = list(cache.layers)
        if prompt:
            layers = [
                (
                    _PROMPT_LAYERS[type(layer)](layer)
                    if type(layer) in _PROMPT_LAYERS
                    else layer
                )
                for layer in layers
            ]
        self.cache = StaticCache.__new__(StaticCache)
        vars(self.cache).update(vars(cache))
        self.cache.layers = layers
        for name, tensor in _cache_tensors(cache).items():
            self.register_buffer(name, tensor, persistent=False)

    def forward(self, input_ids, cache_position):
        for layer in self.cache.layers:
            for attribute, value in vars(layer).items():
                if attribute.endswith(_LENGTH_SUFFIX) and isinstance(
                    value, torch.Tensor
                ):
                    value.copy_(cache_position[0])
            previous = getattr(layer, "has_previous_state", None)
            if isinstance(previous, dict):
                for key in previous:
                    previous[key] = not self.prompt
        return self.model(
            input_ids=input_ids,
            attention_mask=None,
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=self.logits_to_keep,
        ).logits


def _export_cached_lm(module: _CachedLM, args, kwargs, *, dynamic_shapes):
    """Export a ``_CachedLM`` (its stage's ``exporter``): under
    torchdynamo, which sees the cache layers' tensors as the module's
    buffers.  Under sdpa, transformers builds a mask whenever it traces; a
    prompt attends to itself alone, so its causal mask is skipped for
    ``is_causal``, as transformers itself skips it when it runs eagerly."""
    masks = (
        patch.object(
            masking_utils, "_ignore_causal_mask_sdpa", _skip_prompt_mask
        )
        if module.prompt
        else nullcontext()
    )
    with masks:
        return export_model(
            module, args, kwargs, dynamic_shapes=dynamic_shapes, strict=True
        )


def causal_lm_stages(
    model: nn.Module,
    *,
    max_prompt: int,
    cache_len: int,
    logits_to_keep: int = 1,
    decode_tokens: int = 1,
) -> Dict[str, Stage]:
    """The decode and prefill stages of a Hugging Face causal LM, over one
    static cache of ``cache_len`` slots.

    One eager run over Hugging Face's ``StaticCache`` sizes every layer's
    state -- full or sliding attention, keys and values of different widths
    (MLA), linear attention and convolution states -- and every tensor a
    layer holds becomes a buffer of both stages (``_cache_tensors``), so the
    state the prefill writes is what the decode reads.  A sliding layer
    keeps every position: its mask, not its cache, applies the window.
    ``"decode"`` takes ``decode_tokens`` tokens at their cache positions and
    returns the last position's logits; ``"prefill"`` takes a prompt of any
    multiple of ``SEQ_BLOCK`` tokens up to ``max_prompt`` from position 0
    and returns the last ``logits_to_keep`` positions' logits.  The prompt
    attends its own keys and values -- a sliding layer's through its
    window's mask over the prompt -- and writes them into the cache in full
    precision, where the decode's format stores them
    (``store_prompt_chunks``).

    Args:
        model: The causal LM, in eval mode.
        max_prompt: The longest prompt, rounded down to a multiple of
            ``SEQ_BLOCK``; the decode's example starts there.
        cache_len: Slots of each attention layer's cache.
        logits_to_keep: As Hugging Face's argument of that name, for the
            prefill.
        decode_tokens: Positions a decode step writes at once: one, or the
            draft tokens of a speculative-decoding verification step.

    Returns:
        ``{"decode": ..., "prefill": ...}``, in that order: the decode
        stores the cache first, and the prefill fills it in that format.
    """
    model.eval()
    device = next(model.parameters()).device
    cache = StaticCache(config=model.config, max_cache_len=cache_len)
    for index, layer in enumerate(cache.layers):
        # A sliding layer's own cache needs data-dependent control flow.
        if type(layer) is StaticSlidingWindowLayer:
            cache.layers[index] = StaticLayer(cache_len)
    with torch.no_grad():
        model(
            input_ids=torch.zeros(
                1, SEQ_BLOCK, dtype=torch.long, device=device
            ),
            past_key_values=cache,
            use_cache=True,
        )
    cache.reset()
    chunks = max_prompt // SEQ_BLOCK
    dynamic = None
    if chunks > 1:
        chunk = torch.export.Dim("chunk", min=1, max=chunks)
        dynamic = {
            "input_ids": {1: chunk * SEQ_BLOCK},
            "cache_position": {0: chunk * SEQ_BLOCK},
        }
    length = chunks * SEQ_BLOCK
    return {
        "decode": Stage(
            _CachedLM(model, cache, False, 1),
            kwargs={
                "input_ids": torch.zeros(
                    1, decode_tokens, dtype=torch.long, device=device
                ),
                "cache_position": torch.arange(
                    max_prompt, max_prompt + decode_tokens, device=device
                ),
            },
            exporter=_export_cached_lm,
        ),
        "prefill": Stage(
            _CachedLM(model, cache, True, logits_to_keep),
            kwargs={
                "input_ids": torch.zeros(
                    1, length, dtype=torch.long, device=device
                ),
                "cache_position": torch.arange(length, device=device),
            },
            dynamic_shapes=dynamic,
            exporter=_export_cached_lm,
        ),
    }


class Generator:
    """Greedy token generation over a program's ``"decode"`` and optional
    ``"prefill"`` stage, both taking ``(input_ids, cache_position)``, as
    ``causal_lm_stages`` builds them.

    The prompt lengths the prefill takes are the multiples of ``SEQ_BLOCK``
    up to its example's length, or that length alone when it was exported
    at one length; the stop tokens are the model's
    (``generation_config.eos_token_id``).  The program is used as it is:
    prepared, or frozen (``freeze``) or lowered (``lower``) through the
    generator, which then owns the cache folds, the per-length prefill and
    the CUDA-graph replay those forms need.

    Args:
        program: The program, with a ``"decode"`` stage.
        max_positions: Positions the state holds: prompt plus generation.
        replay: On a GPU, replay a frozen or lowered decode step as a CUDA
            graph.
    """

    def __init__(
        self, program: Program, *, max_positions: int, replay: bool = True
    ) -> None:
        decode = program.stages["decode"]
        prefill = program.stages.get("prefill")
        self.program = program
        self.max_positions = max_positions
        self.decode_tokens = decode.kwargs["input_ids"].shape[1]
        self.max_prompt = (
            0 if prefill is None else prefill.kwargs["input_ids"].shape[1]
        )
        # A prefill exported at one length takes only that length; one with
        # a dynamic length any multiple of ``SEQ_BLOCK`` up to it.
        self._prompt_step = (
            SEQ_BLOCK
            if prefill is not None and prefill.dynamic_shapes is not None
            else max(self.max_prompt, 1)
        )
        eos = program.model.generation_config.eos_token_id
        self.eos_token_ids = [eos] if isinstance(eos, int) else list(eos or [])
        self._replay = replay and program.device.type == "cuda"
        # The state a sequence start empties, each tensor with the value
        # its empty form holds: what the stages write, in full precision,
        # holds 0; ``lower`` adds the buffers a lowered decode stores its
        # split caches' main halves in.
        self._empty = [(tensor, 0) for tensor in program.state().values()]
        # Called with each decode step's position after the step, when the
        # lowered decode leaves its cache folds to the caller.
        self._fold = None
        # Recomputes a frozen decode's reads of its folded caches, and the
        # buffer the decode sets when a step folded.
        self._refresh = None
        self._folded = None
        # Whether the program was frozen or lowered through the generator,
        # the forms whose decode step replays.
        self._frozen_or_lowered = False
        self._lowered = False
        self._prompt_graphs = {}
        self.cuda_graph = None
        self.samples = 0
        self.prefill_seconds = 0.0
        self.tokens = 0
        self.decode_seconds = 0.0

    @property
    def device(self) -> torch.device:
        """Where the program runs."""
        return self.program.device

    def freeze(self) -> None:
        """Freeze the program's weights (``Program.freeze``), then what the
        decode computes from a split cache's main halves
        (``freeze_cache_reads``), recomputed after a step that folds."""
        self.program.freeze()
        frozen = freeze_cache_reads(self.program.graphs["decode"])
        if frozen is not None:
            self._refresh, self._folded = frozen
        self._frozen_or_lowered = True
        self.cuda_graph = None

    def lower(self) -> None:
        """Convert and lower the program (``pipeline.lower``), the decode
        with its index arithmetic on the device, so every step runs the
        same ops and can replay as a CUDA graph; the decode's cache folds
        move out of it (``move_folds_out``) and run after each step.  A
        prefill with dynamic shapes is lowered once per prompt length, the
        first time a prompt runs it (``lower_graph``).  The buffers the
        decode stores its split caches in join the state a sequence start
        empties, with the encoding of an empty cache
        (``empty_cache_fills``)."""
        lower(self.program, {"decode": {"host_scalars": False}})
        decode = self.program.graphs["decode"]
        self._empty += [
            (fetch_attr(decode, target), fill)
            for target, fill in empty_cache_fills(decode).items()
        ]
        self._fold = move_folds_out(decode)
        self._lowered = True
        self._frozen_or_lowered = True
        self.cuda_graph = None

    def _prefill_graph(self, length: int):
        """The graph a prompt of ``length`` tokens prefills with."""
        graph = self.program.graphs["prefill"]
        stage = self.program.stages["prefill"]
        if not self._lowered or stage.dynamic_shapes is None:
            return graph
        if length not in self._prompt_graphs:
            decode = self.program.graphs["decode"]
            self._prompt_graphs[length] = lower_graph(
                graph,
                (),
                {
                    "input_ids": torch.zeros(
                        1, length, dtype=torch.long, device=self.device
                    ),
                    "cache_position": torch.arange(length, device=self.device),
                },
                cache_formats=decode.meta.get("cache_formats") or None,
                weight_layout=self.program.weight_layout,
            )
        return self._prompt_graphs[length]

    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Start a sequence: empty the state, write the prompt and return
        the logits of its last token.  The prefill takes the longest
        prefix it accepts -- a multiple of ``SEQ_BLOCK`` up to its example's
        length when its length is dynamic, else that length or nothing --
        none without a prefill stage, and the decode the rest token by
        token."""
        length = input_ids.shape[1]
        step = self._prompt_step
        done = min(length, self.max_prompt) // step * step
        for tensor, fill in self._empty:
            tensor.fill_(fill)
        logits = None
        if done:
            logits = self._prefill_graph(done)(
                input_ids=input_ids[:, :done],
                cache_position=torch.arange(done, device=self.device),
            )[0, -1]
        if self._refresh is not None:
            self._refresh()
        for position in range(done, length):
            logits = self.step(input_ids[0, position].item(), position)
        return logits

    def _capture(self, token: int, position: int) -> None:
        """Capture one decode step as a CUDA graph.  The warmup steps it
        needs write ``token`` at ``position``, as the captured step and its
        first replay do."""
        decode = self.program.graphs["decode"]
        self.static_ids = torch.tensor([[token]], device=self.device)
        self.static_pos = torch.tensor([position], device=self.device)
        # Capture on the graphs' own device: ``torch.cuda.graph`` otherwise
        # captures the current device's stream, which is GPU 0 by default.
        with torch.cuda.device(self.device):
            side = torch.cuda.Stream(self.device)
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side):
                for _ in range(_CAPTURE_WARMUP):
                    decode(
                        input_ids=self.static_ids,
                        cache_position=self.static_pos,
                    )
            torch.cuda.current_stream(self.device).wait_stream(side)
            self.cuda_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                self.cuda_graph, stream=torch.cuda.Stream(self.device)
            ):
                out = decode(
                    input_ids=self.static_ids, cache_position=self.static_pos
                )
        self.static_logits = out[0, -1]
        logger.info("captured the decode step as a CUDA graph")

    def step(self, token: int, position: int) -> torch.Tensor:
        """Write ``token`` at ``position`` and return the next logits.  A
        lowered decode's folds run after the step, and a frozen decode's
        reads of its caches are recomputed after a step that folded.

        Raises:
            NotImplementedError: The decode writes several tokens a step.
        """
        if self.decode_tokens != 1:
            raise NotImplementedError(
                f"the decode writes {self.decode_tokens} tokens a step"
            )
        ids = torch.tensor([[token]], device=self.device)
        positions = torch.tensor([position], device=self.device)
        if not (self._replay and self._frozen_or_lowered):
            logits = self.program.run(
                "decode", input_ids=ids, cache_position=positions
            )[0, -1]
        else:
            if self.cuda_graph is None:
                self._capture(token, position)
            self.static_ids.fill_(token)
            self.static_pos.fill_(position)
            with torch.cuda.device(self.device):
                self.cuda_graph.replay()
            logits = self.static_logits
        if self._fold is not None:
            self._fold(position)
        elif self._folded is not None and bool(self._folded):
            self._refresh()
        return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        min_new_tokens: int = 0,
        eos_token_id=None,
        **unused,
    ) -> torch.Tensor:
        """Greedily continue ``input_ids`` and return prompt plus generation,
        as ``model.generate`` does.

        Args:
            input_ids: ``[1, prompt]`` token ids.
            max_new_tokens: Generation budget.
            min_new_tokens: Steps during which the stop tokens are suppressed.
            eos_token_id: Stop token or tokens; the model's by default.
            **unused: Sampling flags, which greedy decoding has no use for;
                taken so callers can pass ``model.generate``'s.

        Raises:
            ValueError: The prompt and the budget do not fit the state.
            NotImplementedError: The decode writes several tokens a step.
        """
        stops = self.eos_token_ids if eos_token_id is None else eos_token_id
        stops = [stops] if isinstance(stops, int) else list(stops)
        length = input_ids.shape[1]
        if length + max_new_tokens > self.max_positions:
            raise ValueError(
                f"{length} prompt + {max_new_tokens} new tokens exceed the "
                f"{self.max_positions} positions the state holds"
            )
        started = time.perf_counter()
        next_logits = self.prefill(input_ids)
        # Wait for the device, so the prefill time is the prefill's.
        next_logits.max().item()
        prefilled = time.perf_counter()
        generated = []
        for step in range(max_new_tokens):
            if step < min_new_tokens:
                next_logits = next_logits.clone()
                next_logits[stops] = float("-inf")
            token = next_logits.argmax().item()
            generated.append(token)
            if token in stops or step == max_new_tokens - 1:
                break
            next_logits = self.step(token, length + step)
        self.samples += 1
        self.prefill_seconds += prefilled - started
        self.tokens += len(generated)
        self.decode_seconds += time.perf_counter() - prefilled
        if self.samples % _LOG_EVERY == 0:
            logger.info(
                "%d samples: prefill %.2f s each, decode %.0f ms per token "
                "over %d tokens",
                self.samples,
                self.prefill_seconds / self.samples,
                1000 * self.decode_seconds / max(self.tokens, 1),
                self.tokens,
            )
        return torch.cat(
            [input_ids, torch.tensor([generated], device=input_ids.device)], 1
        )
