"""The order in which ``transform()`` stores the elements of weights, tables and
caches, and their dtypes.

A model can pick or place values element by element, as the pairs of a rotary
embedding. They are computed in the order that keeps such elements side by side
(``codegen/transform/dim_order.py``): the DMA sends a request for each run."""

import re

import pytest
import torch
import torch.nn.functional as F

# Registers ``transformers::grouped_mm_fallback``.
import transformers.integrations.moe  # noqa: F401
from helpers import (
    BF16,
    STAGE,
    Function,
    Linears,
    Scheme,
    accelerator,
    as_tuple,
    bf16,
    compile_model,
    compile_program,
    heads,
    linear,
    lower,
    quantizer_for,
    transform_and_compare,
)

from voyager_compiler import Program, Stage, program
from voyager_compiler.backend.trainium import TRN2

HEADS, WIDTH, ROWS, FEATURES = 2, 128, 64, 64
# Of sums in another order; a wrong order gives an error of about 1.
ROUNDING = 0.03


# The order of elements


def lone_elements(run):
    """The parts of buffers and tiles that a copy reads or writes and in which
    no two elements lie side by side."""
    text = (run.folder / "synchronized.txt").read_text()
    types = dict(re.findall(r"%(\S+) = .* : (memref<[^>]*>)", text))
    copied = re.findall(r"async_(?:load|store)\(%([\w.]+), %([\w.]+)", text)
    parts = {types[name] for pair in copied for name in pair if name in types}
    # What the CPU reads or writes are all other parts in DRAM.
    parts |= {part for part in types.values() if "dram" in part}
    found = set()
    for part in parts:
        shape = re.match(
            r"memref<((?:\d+x)+)\w+, \w+, strides \[([^\]]*)\]", part
        )
        if shape is None:
            continue
        sizes = [int(n) for n in shape[1].split("x")[:-1]]
        steps = [
            int(n) if n.strip("-").isdigit() else 0
            for n in shape[2].split(", ")
        ]
        apart = [step for n, step in zip(sizes, steps) if n > 1 and step > 0]
        if apart and min(apart) > 1:
            found.add(part)
    return found


def ops_of(lowered):
    """How many of each op a lowered program has."""
    count = {}
    for module in lowered.graphs[STAGE].modules():
        for node in module.graph.nodes if hasattr(module, "graph") else ():
            if node.op == "call_function" and hasattr(node.target, "_schema"):
                name = node.target._schema.name.split("::")[1]
                count[name] = count.get(name, 0) + 1
    return count


def check(
    make,
    inputs,
    folder,
    monkeypatch,
    scheme="BF16",
    has_long_runs=True,
):
    """Compiles ``make()``, lowered with and without the pass that orders the
    elements: both give the same, up to the rounding of sums. With
    ``has_long_runs`` some copy takes elements that lie apart without the pass,
    and none with it.

    Returns:
        How many of each op the program has without the pass and with it.
    """

    def lowered():
        torch.manual_seed(0)
        model = make().to(BF16).requires_grad_(False)
        own = lower(model, inputs, scheme)
        return own, as_tuple(own.run(STAGE, *inputs))

    with monkeypatch.context() as without:
        without.setattr(program, "reorder_stepped_reads", lambda *args: {})
        plain, expected = lowered()
    ordered, given = lowered()
    for old, new in zip(expected, given, strict=True):
        error = (old.float() - new.float()).norm() / old.float().norm()
        assert error < ROUNDING, f"the order changes a value: {error}"
    counts = ops_of(plain), ops_of(ordered)
    before, after = (
        lone_elements(compile_program(own, {STAGE: to}, priced=False)[STAGE])
        for own, to in ((plain, folder / "before"), (ordered, folder / "after"))
    )
    if has_long_runs:
        assert before and not after
    return counts


def rotate(x, cos, sin):
    """The rotary embedding of the pairs ``(x0, x1), (x2, x3), ...``."""
    even, odd = x.unflatten(-1, (-1, 2)).unbind(-1)
    return x * cos + torch.stack([-odd, even], -1).flatten(-2) * sin


class Rotary(torch.nn.Module):
    """An attention whose queries and keys are normalized and rotated; with
    ``cos`` and ``sin`` as inputs, or its own."""

    def __init__(self):
        super().__init__()
        size = HEADS * WIDTH
        self.q, self.k, self.v = (linear(FEATURES, size) for _ in range(3))
        self.out = linear(size, FEATURES)
        self.norm = torch.nn.Parameter(torch.rand(WIDTH) + 0.5)
        angle = torch.rand(ROWS, WIDTH // 2).repeat_interleave(2, -1) * 6
        self.register_buffer("cos", angle.cos())
        self.register_buffer("sin", angle.sin())

    def forward(self, x, *tables):
        cos, sin = tables or (self.cos, self.sin)
        q, k = (
            rotate(
                F.rms_norm(heads(f(x), HEADS), self.norm.shape, self.norm),
                cos,
                sin,
            )
            for f in (self.q, self.k)
        )
        y = F.scaled_dot_product_attention(q, k, heads(self.v(x), HEADS))
        return self.out(y.transpose(1, 2).flatten(-2))


def test_a_linear_writes_the_even_features_of_a_rotary_first(
    tmp_path, monkeypatch
):
    check(Rotary, (bf16(1, ROWS, FEATURES),), tmp_path, monkeypatch)


def test_an_order_stays_in_a_block(tmp_path, monkeypatch):
    """A head of 128 features has two blocks of 64 with a scale each: each block
    keeps its elements, the 32 even ones ahead."""
    inputs = (bf16(1, ROWS, FEATURES),)
    check(Rotary, inputs, tmp_path, monkeypatch, "MXNF4")


def test_a_table_with_two_readers_is_made_once(tmp_path, monkeypatch):
    """In the order that both layers read. The tables of two axes lie side by
    side in it, with each angle for a pair."""

    def joined_tables(ids):
        size = WIDTH // 4
        frequency = 0.5 ** (torch.arange(size, dtype=torch.float32) / 8)
        angles = [axis[:, None].float() * frequency for axis in ids]
        return [
            torch.cat(
                [f(a).repeat_interleave(2, -1).to(BF16) for a in angles], -1
            )
            for f in (torch.cos, torch.sin)
        ]

    class Layers(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first, self.second = Rotary(), Rotary()

        def forward(self, x, ids):
            tables = [table * 0.5 for table in joined_tables(ids)]
            return self.second(self.first(x, *tables), *tables)

    inputs = bf16(1, ROWS, FEATURES), torch.randint(0, 9, (2, ROWS))
    without, ordered = check(Layers, inputs, tmp_path, monkeypatch)
    for op in ("cos", "sin", "mul"):
        assert ordered[op] <= without[op]


def test_a_cache_keeps_the_order_that_a_result_has(tmp_path, monkeypatch):
    """Keys go into a cache through a ``cond``, and the program returns it: they
    stay in the model's order."""

    class Step(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.rotary = Rotary()
            self.register_buffer("cache", torch.randn(1, HEADS, ROWS, WIDTH))

        def forward(self, x, is_full):
            own = self.rotary
            q, k = (
                rotate(heads(f(x), HEADS), own.cos, own.sin)
                for f in (own.q, own.k)
            )
            cache = torch.cond(
                is_full,
                lambda cache, new: cache * 0.5 + new,
                lambda cache, new: cache.clone(),
                (self.cache, k),
            )
            self.cache.copy_(cache)
            return cache * 2.0

    inputs = bf16(1, ROWS, FEATURES), torch.tensor(True)
    check(Step, inputs, tmp_path, monkeypatch, has_long_runs=False)


def test_the_gate_and_up_of_experts_are_stored_apart(tmp_path, monkeypatch):
    """gpt-oss has both in turn in one weight: every group of rows is multiplied
    by the weight of its expert."""
    experts, rows, hidden = 4, 64, 128

    def f(x, picked, ends, weight, bias):
        y = torch.ops.transformers.grouped_mm_fallback(x, weight, ends)
        y = y + bias[picked]
        return F.silu(y[:, ::2]) * y[:, 1::2]

    def make():
        shapes = (experts, FEATURES, 2 * hidden), (experts, 2 * hidden)
        return Function(f, *shapes)

    picked = torch.arange(experts).repeat_interleave(rows // experts)
    ends = torch.arange(1, experts + 1, dtype=torch.int32) * (rows // experts)
    inputs = bf16(rows, FEATURES), picked, ends
    check(make, inputs, tmp_path, monkeypatch)


def test_a_stack_that_a_linear_reads_becomes_a_cat(tmp_path, monkeypatch):
    """Sine and cosine in turn: the weight takes them side by side."""

    def body(linears, x, angle):
        table = torch.stack([angle.sin(), angle.cos()], -1).flatten(-2)
        return x + linears[0](table)

    inputs = bf16(ROWS, FEATURES), bf16(ROWS, WIDTH // 2)
    check(
        lambda: Linears(body, [(WIDTH, FEATURES)]),
        inputs,
        tmp_path,
        monkeypatch,
    )


def test_a_step_over_a_stack_reads_one_piece(tmp_path, monkeypatch):
    def f(x, y):
        z = torch.stack([x, y], -1).flatten(-2)[..., 17:97:2]
        return torch.relu(z) + z

    inputs = bf16(2, 16, 64), bf16(2, 16, 64)
    check(lambda: Function(f), inputs, tmp_path, monkeypatch)


def test_a_stack_in_blocks_takes_as_many_ops_at_any_width(
    tmp_path, monkeypatch
):
    """The stack's elements are picked by views of whole blocks, not block by
    block: each op makes the kernels slower to plan."""

    def body(linears, x):
        return linears[0](torch.stack([x * 2, x], -1).flatten(-2))

    counts = []
    for width in (128, 2048):
        _, ops = check(
            lambda: Linears(body, [(width, FEATURES)]),
            (bf16(2, width // 2),),
            tmp_path / str(width),
            monkeypatch,
            "MXINT8",
        )
        counts.append(ops)
    assert counts[0] == counts[1]


def test_a_table_joined_along_its_rows_is_not_cut(tmp_path, monkeypatch):
    """A cat along another dim than the order's has all its pieces in each run;
    one of them is computed and takes no other order."""

    def body(linears, x, even, odd, rest):
        table = torch.stack([even, odd], -1).flatten(-2)
        table = torch.cat([table, torch.relu(rest)], 0)
        y = linears[0](x) * table
        return y[..., 0::2] - y[..., 1::2], torch.relu(rest)

    pieces = bf16(4, WIDTH // 2), bf16(4, WIDTH // 2), bf16(4, WIDTH)
    check(
        lambda: Linears(body, [(FEATURES, WIDTH)]),
        (bf16(8, FEATURES), *pieces),
        tmp_path,
        monkeypatch,
        has_long_runs=False,
    )


# Scales and angles


def test_one_tensor_at_two_places_has_the_scales_of_each(tmp_path):
    """A GEMM reads the blocks of its first operand along the rows, and those
    of its second along the columns. A state is one tensor like any other."""

    class Attends(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("state", bf16(1, 2, WIDTH, FEATURES))
            self.linear = linear(FEATURES, FEATURES)

        def forward(self, x):
            y = F.scaled_dot_product_attention(x, x, x)
            return self.linear(self.state) @ y.transpose(-1, -2)

    inputs = (bf16(1, 2, WIDTH, FEATURES),)
    run = compile_model(Attends(), inputs, tmp_path, "MXINT8")
    # Of 128 rows and 64 columns, in blocks of 16.
    assert "2x128x4xfp8_e8m0" in run.fused and "2x8x64xfp8_e8m0" in run.fused


class AttendsCaches(torch.nn.Module):
    """Writes its tokens into two caches and attends all that they hold."""

    def __init__(self):
        super().__init__()
        shape = 1, HEADS, 3 * ROWS, WIDTH // HEADS
        self.register_buffer("keys", torch.zeros(shape, dtype=BF16))
        self.register_buffer("values", torch.zeros(shape, dtype=BF16))
        self.linear = linear(WIDTH, WIDTH)

    def write(self, x, at):
        y = heads(self.linear(x), HEADS)
        self.keys.index_copy_(2, at, y)
        self.values.index_copy_(2, at, y * 2)
        return y

    def forward(self, x, at):
        y = self.write(x, at)
        seen = torch.arange(3 * ROWS) <= at[:, None]
        return F.scaled_dot_product_attention(y, self.keys, self.values, seen)


def test_a_cache_that_two_stages_attend_stays_in_bf16(tmp_path):
    """Each stage quantizes what it attends with scales of its own, so neither
    can read what the other quantized."""
    model = AttendsCaches().to(BF16).eval()
    stages = {
        "prefill": Stage(model, (bf16(1, ROWS, WIDTH), torch.arange(ROWS))),
        "decode": Stage(model, (bf16(1, 1, WIDTH), torch.tensor([ROWS]))),
    }
    config = accelerator("MXINT8")
    quantizer = quantizer_for("MXINT8", config)
    own = Program(model, quantizer, stages, config=config)
    with torch.no_grad():
        calls = [(name, stage.args, {}) for name, stage in stages.items()]
        own.calibrate([calls] * 2)
        own.convert()
        transform_and_compare(own, keep_fp32=False)
    compile_program(own, {stage: tmp_path / stage for stage in stages})
    assert own.state()["keys"].dtype == own.state()["values"].dtype == BF16


@pytest.mark.parametrize("at", [0, ROWS + 6])
def test_a_token_attends_the_open_block_of_its_cache(tmp_path, at):
    """The newest tokens are kept apart in bf16 until they fill a block, which
    is quantized then. An attention of one query has little work, but is not
    written out as products of the whole blocks alone."""
    model = AttendsCaches()
    closed = at // ROWS * ROWS
    for cache in (model.keys, model.values):
        cache[:, :, :closed] = bf16(1, HEADS, closed, WIDTH // HEADS)
    inputs = bf16(1, 1, WIDTH), torch.tensor([at])
    compile_model(model, inputs, tmp_path, "MXINT8")


class ReadsPrompt(AttendsCaches):
    """Writes the tokens of a prompt into the caches, but attends them as they
    are."""

    def forward(self, x):
        y = self.write(x, torch.arange(x.shape[1]))
        return F.scaled_dot_product_attention(y, y, y * 2, is_causal=True)


def test_a_prompt_fills_the_cache_that_a_later_stage_quantizes(tmp_path):
    """The stage that attends a cache chooses its form, here whole blocks and
    the open one. The prompt's stage stands ahead of it and writes both."""
    prefill, decode = ReadsPrompt(), AttendsCaches()
    # One set of weights and caches.
    prefill.__dict__.update(decode.__dict__)
    tokens = ROWS + 6
    stages = {
        "prefill": Stage(prefill.to(BF16).eval(), (bf16(1, tokens, WIDTH),)),
        "decode": Stage(
            decode.to(BF16).eval(), (bf16(1, 1, WIDTH), torch.tensor([tokens]))
        ),
    }
    config = accelerator("MXINT8")
    quantizer = quantizer_for("MXINT8", config)
    own = Program(decode, quantizer, stages, config=config)
    with torch.no_grad():
        own.convert()
        transform_and_compare(own, keep_fp32=False)
    compile_program(own, {stage: tmp_path / stage for stage in stages})


class LayersShareCaches(AttendsCaches):
    """Two layers attend one pair of caches, whose single head of keys and of
    values two heads of queries share."""

    def __init__(self):
        super().__init__()
        self.keys, self.values = self.keys[:, :1], self.values[:, :1]
        self.second = linear(WIDTH, WIDTH)

    def write(self, x, at):
        y = heads(self.linear(x), HEADS)
        self.keys.index_copy_(2, at, y[:, :1])
        self.values.index_copy_(2, at, y[:, :1] * 2)
        return y

    def forward(self, x, at, mask):
        y = self.write(x, at)
        for layer in (self.second, None):
            keys, values = (
                cache[:, :, None].expand(-1, -1, HEADS, -1, -1).flatten(1, 2)
                for cache in (self.keys, self.values)
            )
            scores = y @ keys.transpose(-1, -2) + mask
            y = scores.softmax(-1) @ values
            if layer is not None:
                y = heads(layer(y.transpose(1, 2).flatten(2)), HEADS)
        return y


class WritesPrompt(LayersShareCaches):
    def forward(self, x):
        return self.write(x, torch.arange(x.shape[1]))


def test_layers_that_share_a_cache_read_what_is_stored(tmp_path):
    """Both layers quantize the keys alike, so the cache is stored as codes and
    no longer in bf16. Neither layer may still read it so."""
    decode, prefill = LayersShareCaches(), WritesPrompt()
    # One set of weights and caches.
    prefill.__dict__.update(decode.__dict__)
    mask = torch.where(torch.arange(3 * ROWS) > ROWS, -1e30, 0.0).to(BF16)
    token = bf16(1, 1, WIDTH), torch.tensor([ROWS]), mask
    stages = {
        "prefill": Stage(prefill.to(BF16).eval(), (bf16(1, ROWS, WIDTH),)),
        "decode": Stage(decode.to(BF16).eval(), token),
    }
    config = accelerator("MXINT8")
    quantizer = quantizer_for("MXINT8", config)
    own = Program(decode, quantizer, stages, config=config)
    with torch.no_grad():
        own.convert()
        transform_and_compare(own, keep_fp32=False)
    compile_program(own, {stage: tmp_path / stage for stage in stages})


class PromptOf(torch.nn.Module):
    """Writes a prompt into the caches of ``model``, a part of it: they have
    other names here than in ``model`` itself."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.write(x, torch.arange(x.shape[1]))


@pytest.mark.parametrize(
    "names", ["one_cache_two_names", "two_caches_one_name"]
)
@pytest.mark.parametrize(
    "scheme, config",
    [("MXINT8", None), ("FP8", None), ("FP8_IEEE", TRN2)],
    ids=["MXINT8", "FP8", "trn2"],
)
def test_stages_know_a_cache_by_its_tensor(names, scheme, config, tmp_path):
    """The decode stores its caches as codes. So does a prompt that has another
    name for them, and a draft model with caches of its own of the same name
    keeps out of them."""
    decode, draft = LayersShareCaches(), WritesPrompt()
    mask = torch.where(torch.arange(3 * ROWS) > ROWS, -1e30, 0.0).to(BF16)
    # Small numbers, so that the decode attends all tokens alike.
    prompt, token = bf16(1, ROWS, WIDTH) / 8, bf16(1, 1, WIDTH) / 8
    if names == "one_cache_two_names":
        written = {"prefill": PromptOf(decode)}
    else:
        prefill = WritesPrompt()
        # One set of weights and caches.
        prefill.__dict__.update(decode.__dict__)
        written = {"prefill": prefill, "draft": draft}
    stages = {
        name: Stage(module.to(BF16).eval(), (prompt * (nth + 1),))
        for nth, (name, module) in enumerate(written.items())
    }
    attended = token, torch.tensor([ROWS]), mask
    stages["decode"] = Stage(decode.to(BF16).eval(), attended)
    config = config or accelerator(scheme)
    quantizer = quantizer_for(scheme, config)
    model = torch.nn.ModuleList([decode, *written.values()])
    own = Program(model, quantizer, stages, config=config)
    with torch.no_grad():
        calls = [(name, stage.args, {}) for name, stage in stages.items()]
        own.calibrate([calls] * 2)
        # A lost prompt shows only if the caches do not hold it yet.
        for cache in own.state().values():
            cache.zero_()
        own.convert()
        transform_and_compare(own, keep_fp32=False)
    compile_program(own, {stage: tmp_path / stage for stage in stages})


class QueriesAttend(torch.nn.Module):
    """Queries that the model learned attend the tokens of a prompt."""

    TOKENS, WIDTH, HEADS = 201, 256, 8

    def __init__(self):
        super().__init__()
        self.queries = torch.nn.Embedding(self.TOKENS, self.WIDTH, dtype=BF16)

    def forward(self, prompt):
        queries = heads(self.queries.weight[None] * 2, self.HEADS)
        keys = heads(prompt, self.HEADS)
        return F.scaled_dot_product_attention(queries, keys, keys)


def test_a_constant_that_two_stages_pad_is_stored_once(tmp_path):
    """The vector unit takes the attention to the short prompt, whose features
    are padded, and the array the other, whose queries are. The queries are
    stored as they are, and each stage pads them as it loads them."""
    model = QueriesAttend().eval()
    stages = {
        name: Stage(model, (bf16(1, tokens, model.WIDTH),))
        for name, tokens in {"short": 16, "long": 128}.items()
    }
    own = Program(model, None, stages, config=accelerator("BF16"))
    with torch.no_grad():
        own.convert()
        transform_and_compare(own, keep_fp32=False)
    made = compile_program(own, {stage: tmp_path / stage for stage in stages})
    stored = {
        stage: re.findall(
            r"%(queries\S*) = get_attr .*<([\dx]+)bf16", run.fused
        )
        for stage, run in made.items()
    }
    assert stored["short"] == stored["long"]
    ((_, shape),) = stored["long"]
    assert shape == "1x8x201x32x"
    assert not made["short"].lines("aten.scaled_dot_product_attention")
    assert made["long"].lines("aten.scaled_dot_product_attention")


class AddsTable(torch.nn.Module):
    """Adds a table of the numbers up to 63, ``step`` apart."""

    def __init__(self, step):
        super().__init__()
        self.step = step

    def forward(self, x):
        return F.silu(x) + (torch.arange(64) * self.step).to(x.dtype)


def test_a_shared_constant_has_one_name(tmp_path):
    """The second and the third stage hold one table, by a name that the first
    one has given to its own."""
    x = bf16(4, 64)
    stages = {
        name: Stage(AddsTable(step), (x,))
        for name, step in {"first": 1, "second": 2, "third": 2}.items()
    }
    own = Program(torch.nn.Module(), None, stages, config=accelerator("BF16"))
    with torch.no_grad():
        own.convert()
        transform_and_compare(own, keep_fp32=False)
    compile_program(own, {stage: tmp_path / stage for stage in stages})
    first, second, third = (
        [name for name, _ in own.graphs[stage].named_buffers()]
        for stage in stages
    )
    assert first != second == third


def test_a_weights_block_scales_are_stored_by_block(tmp_path):
    """``[blocks, features]``, once for prefill and decode. The tile of a decode
    has few blocks of many features, and loads long runs of them."""
    block, features, reduction = 64, 512, 2048
    # A scale is one byte, and the DMA asks for up to this many at once.
    request = 64
    spec = f"int8,qs=microscaling,bs={block},ax=-1,pot=1"
    scheme = Scheme(block, spec, 1, ("int8",))
    config = accelerator(scheme, scratchpad_size=1 << 18)
    model = linear(reduction, features).to(BF16).eval()
    stages = {
        "prefill": Stage(model, (bf16(128, reduction),)),
        "decode": Stage(model, (bf16(1, reduction),)),
    }
    own = Program(model, quantizer_for(scheme, config), stages, config=config)
    with torch.no_grad():
        own.calibrate([[("prefill", stages["prefill"].args, {})]] * 2)
        own.convert()
        transform_and_compare(own, keep_fp32=False)

    def scale_of(graph):
        """The scale that the GEMM reads, as stored, and whether it swaps it."""
        (gemm,) = [n for n in graph.graph.nodes if "weight_scale" in n.kwargs]
        scale = gemm.kwargs["weight_scale"]
        is_swapped = scale.op != "get_attr"
        stored = scale.args[0] if is_swapped else scale
        assert stored.op == "get_attr"
        return stored.name, tuple(stored.shape), is_swapped

    blocks = reduction // block
    name, shape, _ = scale_of(own.graphs["decode"])
    assert shape == (blocks, features)
    # A decode reads it as its loads swap it, a prefill as it lies.
    assert scale_of(own.graphs["decode"]) == (name, shape, True)
    assert scale_of(own.graphs["prefill"]) == (name, shape, False)
    made = compile_program(own, {stage: tmp_path / stage for stage in stages})

    text = (made["decode"].folder / "synchronized.txt").read_text()
    tile = re.search(rf"%{name}_tile = voyager.alloc\(\[(\d+), (\d+)\]", text)
    load = re.search(rf"async_load\(%{name}, .*", text)[0]
    held_features, held_blocks = map(int, tile.groups())
    assert held_blocks < blocks, "the tile does not cut the reduction"
    run = held_features if "permutation=[1, 0]" in load else held_blocks
    assert run >= request


def test_sines_of_a_float32_angle_meet_16_bit_values(tmp_path):
    """The angles stay in float32 where the build has none: bf16 holds 1,000 rad
    to the nearest 4."""

    def rotary(x, positions, frequencies):
        angles = positions[:, None].float() * frequencies.float()
        even, odd = x.chunk(2, -1)
        return (even * angles.cos() - odd * angles.sin()).to(x.dtype)

    positions = torch.arange(32, dtype=BF16) * 32
    frequencies = torch.linspace(0.1, 1, FEATURES // 2, dtype=BF16)
    inputs = bf16(32, FEATURES), positions, frequencies
    run = compile_model(rotary, inputs, tmp_path, on_cpu=["mul"])
    assert run.ops == [["mul_1", "mul_2", "sub"]]


def test_the_array_multiplies_two_results_of_it(tmp_path):
    """The model wrote every GEMM in 16 bits, so the results that the array
    gives in float32 are cast down for a GEMM of two of them."""
    first, second = bf16(64, 128), bf16(64, 96)

    def f(x):
        return F.silu(x @ first).transpose(-1, -2) @ F.silu(x @ second)

    config = accelerator("BF16", accumulation_dtype="float32")
    run = compile_model(f, (bf16(256, 64),), tmp_path, "BF16", config)
    assert len(run.lines("voyager.matmul")) == 3


def test_a_norm_beside_float32_weights_has_the_dtype_of_its_input(tmp_path):
    """As a model has them under autocast. The norm is written as single ops,
    of which none may turn to float32: no unit takes that beside bf16."""
    scale, shift = torch.rand(2, FEATURES)

    def f(x):
        return F.relu(F.group_norm(x, 4, scale, shift))

    run = compile_model(f, (bf16(1, FEATURES, 16, 16),), tmp_path, "BF16")
    assert run.ops == [
        ["mean_dim", "sub_tensor", "mul_tensor", "mean_dim_1", "add_tensor"],
        [
            "sub_tensor",
            "mul_tensor_1",
            "mul_tensor_2",
            "add_tensor_1",
            "relu",
        ],
    ]
