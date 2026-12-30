"""Linears that become one, and what the programs of a model share
(``codegen/fusion/README.md``, 1.1 and 2.4 to 2.7)."""

import re

import pytest
import torch
import torch.nn.functional as F
from fusion_record import (
    MATRIX_OPS,
    assert_pattern,
    kernel_of,
    ops_of_kind,
    stacked_kernels,
)
from helpers import (
    BF16,
    CONFIG,
    Linears,
    accelerator,
    bf16,
    compile_model,
    compile_program,
    linear,
    positive,
    quantizer_for,
    transform_and_compare,
)

from voyager_compiler import Program, Stage

WIDTH = 256


def each(linears, x):
    return tuple(linear(x) for linear in linears)


def by_turns(linears, x):
    gate, up = each(linears, x)
    return F.silu(gate) * up


# Which linears are one


def test_a_stack_takes_a_third_linear(tmp_path):
    def body(linears, x):
        return by_turns(linears[:2], x), linears[2](x)

    model = Linears(body, [(64, 128)] * 3)
    run = compile_model(model, (bf16(64, 64),), tmp_path, "FP8", priced=False)
    assert stacked_kernels(run) == run.kernels and len(run.kernels) == 1
    alone = [op for op in ops_of_kind(run, *MATRIX_OPS) if kernel_of(run, op)]
    assert not alone, "a linear that is not in the stack"
    assert_pattern(run, merged=["quantize_default", "silu", "mul"])


def test_gate_and_up_share_a_kernel_for_one_token(tmp_path):
    """In bf16 the vector unit computes them, as a ``mul`` and a ``sum`` each,
    and stacks none."""
    model = Linears(by_turns, [(WIDTH, WIDTH)] * 2)
    inputs = (bf16(1, WIDTH),)
    run = compile_model(model, inputs, tmp_path, "BF16", priced=False)
    assert not stacked_kernels(run)
    assert len(ops_of_kind(run, "sum")) == 2
    assert_pattern(run)


def test_only_linears_of_one_unit_stack(tmp_path):
    """For one token the matrix-vector unit takes the two in MXNF4. The third,
    in bf16, has a pass of the vector unit in their kernel."""
    model = Linears(each, [(WIDTH, WIDTH)] * 3)
    run = compile_model(
        model,
        (bf16(1, WIDTH),),
        tmp_path,
        "MXNF4",
        priced=False,
        unquantized=("linears.2",),
    )
    (stack,) = stacked_kernels(run)
    passes = [(one["units"], one["ops"]) for one in stack["passes"]]
    (total,) = ops_of_kind(run, "sum")
    (on_matrix_vector_unit,) = [ops for units, ops in passes if "mvm" in units]
    assert total not in on_matrix_vector_unit
    assert any(units == "vector" and total in ops for units, ops in passes)
    assert_pattern(run, merged=None)


def test_a_linear_without_a_bias_stacks_with_one_that_has_one(tmp_path):
    """It counts as zeros. A bias that holds a zero is no table of codes."""
    model = Linears(each, [(WIDTH, 128)] * 2, [True, False])
    with torch.no_grad():
        model.linears[0].bias[3] = 0
    run = compile_model(model, (positive(64, WIDTH),), tmp_path)
    assert len(run.kernels) == len(run.lines("voyager.matmul")) == 1


def test_a_weight_that_a_linear_on_another_input_reads_is_not_stacked(tmp_path):
    """It would be stored twice."""

    def body(linears, x, y):
        a, b = linears
        return a(x), b(x), a(torch.exp(y))

    inputs = positive(64, WIDTH), positive(64, WIDTH)
    run = compile_model(Linears(body, [(WIDTH, 128)] * 2), inputs, tmp_path)
    assert len(run.lines("voyager.matmul")) == 3


def test_a_linear_that_is_read_in_halves_stores_them_by_turns(tmp_path):
    """GeGLU: ``silu`` and ``mul`` read the halves of each two vectors."""

    def body(linears, x):
        a, b = linears[0](x).chunk(2, -1)
        return F.silu(a) * b

    model = Linears(body, [(WIDTH, 512)])
    run = compile_model(model, (positive(64, WIDTH),), tmp_path)
    assert len(run.kernels) == 1
    assert f"x{2 * CONFIG.vector_lanes}xbf16>" in run.fused


def test_images_that_pass_the_same_linears_read_one_stack(tmp_path):
    """Each stacks ``q``, ``k`` and ``v`` alike, so the joined weight is stored
    once, and the three no longer."""

    def body(linears, *images):
        return [linear(torch.exp(x)) for x in images for linear in linears]

    model = Linears(body, [(WIDTH, 128)] * 3, [True] * 3)
    inputs = positive(64, WIDTH), positive(64, WIDTH)
    run = compile_model(model, inputs, tmp_path)
    assert len(run.lines("voyager.matmul")) == 2
    stored = run.graph_module.meta["fused"].stored
    assert len([path for path in stored if "weight" in path]) == 1
    # What reads it twice would lie in DRAM twice.
    reads = [line for line in run.fused.split("\n") if "get_attr" in line]
    assert sum("weight" in line for line in reads) == 1


def test_what_a_stacked_linear_gives_lies_in_no_cat(tmp_path):
    """The kernel stores both results as one, and the CPU makes the cat of a
    copy. A price that has every second element of the first one in the cat
    lets the GEMM that reads it take a slower plan (``helpers.py`` compares the
    price with the count)."""

    def body(linears, x):
        first, second = each(linears, x)
        doubled = torch.stack([first, first], -1).flatten(-2)
        return doubled, first @ first.transpose(-1, -2), second

    model = Linears(body, [(96, 128), (96, 64)])
    run = compile_model(model, (positive(32, 96),), tmp_path, "BF16")
    assert len(stacked_kernels(run)) == 1 and len(run.kernels) == 2


# Programs of one model


def compile_stages(module, stages, folder, scheme=None):
    """Compiles stages of a model in their order. Gives what fusion made of
    each: the constants that it stores, and those that it joined."""
    examples = {name: Stage(*stage) for name, stage in stages.items()}
    config = accelerator(scheme)
    quantizer = quantizer_for(scheme, config)
    program = Program(module.to(BF16), quantizer, examples, config=config)
    program.convert()
    with torch.no_grad():
        transform_and_compare(program, keep_fp32=False)
    folders = {name: folder / name for name in stages}
    compiled = compile_program(program, folders)
    return {n: run.graph_module.meta["fused"] for n, run in compiled.items()}


def test_a_second_stage_reads_zeros_of_another_shape_from_a_stack(tmp_path):
    """The shift of its group norm has the contents of the linears' biases,
    which the first stage stores joined, but is one value a channel."""

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.query = linear(WIDTH, 64, True)
            self.key = linear(WIDTH, 64, True)
            self.norm = torch.nn.GroupNorm(8, 64)
            for zeros in (self.query.bias, self.key.bias):
                torch.nn.init.zeros_(zeros)

        def forward(self, x, image=None):
            heads = self.query(x), self.key(x)
            return (
                heads if image is None else (*heads, F.relu(self.norm(image)))
            )

    model = Model()
    x, image = positive(16, WIDTH), positive(1, 64, 16, 16)
    stages = {"encode": (model, (x,)), "decode": (model, (x, image))}
    made = compile_stages(model, stages, tmp_path)
    assert not any("norm_bias" in path for path in made["decode"].stored)


@pytest.mark.parametrize("is_gated", [False, True])
def test_a_second_stage_reads_both_halves_of_a_linear(is_gated, tmp_path):
    """The first stage stores the gate and the up of one linear by turns. The
    second one wants the linear's whole result, or the same two halves."""

    class Gated(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up = linear(WIDTH, 256)

        def forward(self, x, is_gated=True):
            both = self.gate_up(x)
            gate, up = both.chunk(2, -1)
            return F.silu(gate) * up if is_gated else both

    model = Gated()
    stages = {
        "prefill": (model, (positive(16, WIDTH),)),
        "decode": (model, (positive(32, WIDTH), is_gated)),
    }
    made = compile_stages(model, stages, tmp_path)
    assert len(made["prefill"].parameters) == 1
    assert made["decode"].parameters == []
    if is_gated:
        (first,), (second,) = (made[stage].kernels for stage in stages)
        assert first[0] == second[0]


def test_a_second_stage_reads_the_stack_of_the_first(tmp_path):
    """It stacks the same linears, and stores nothing of its own."""
    model = Linears(by_turns, [(WIDTH, 128)] * 2)
    stages = {
        "prefill": (model, (positive(16, WIDTH),)),
        "decode": (model, (positive(32, WIDTH),)),
    }
    made = compile_stages(model, stages, tmp_path)
    prefill, decode = made["prefill"], made["decode"]
    assert len(prefill.parameters) == 1 and decode.parameters == []
    assert set(decode.stored) <= set(prefill.stored)


@pytest.mark.parametrize("scheme", [None, "MXINT8"])
def test_loads_cut_a_weight_out_of_what_is_stored_joined(tmp_path, scheme):
    """The linears of the second stage read two inputs, so it cannot stack
    them as the first one does. Weights and biases are declared once, and
    nothing is cut beside a kernel (1.1)."""

    def on_one(linears, x):
        return tuple(linear(x) for linear in linears)

    def on_two(linears, x, y):
        first, second = linears
        return first(x), second(y)

    shapes = [(WIDTH, WIDTH)] * 2
    model, apart = (
        Linears(body, shapes, [True] * 2) for body in (on_one, on_two)
    )
    apart.linears = model.linears
    x, y = bf16(64, WIDTH), bf16(64, WIDTH)
    stages = {"same": Stage(model, (x,)), "apart": Stage(apart, (x, y))}
    config = accelerator(scheme)
    quantizer = quantizer_for(scheme, config)
    program = Program(model.to(BF16), quantizer, stages, config=config)
    program.convert()
    with torch.no_grad():
        transform_and_compare(program, keep_fp32=False)
    folders = {name: tmp_path / name for name in stages}
    compiled = compile_program(program, folders, check_kernels=True)
    fused = compiled["apart"].fused
    read = re.findall(r"get_attr (\S*_stacked\S*)", fused)
    assert read and len(read) == len(set(read))
    assert not re.search(r"^  %\S+ = aten\.slice", fused, re.M)


def test_a_weight_that_an_earlier_stage_stores_alone_is_not_stacked(tmp_path):
    model = Linears(by_turns, [(WIDTH, 128)] * 2)
    alone = Linears(lambda linears, x: linears[0](x), [(WIDTH, 128)])
    alone.linears[0] = model.linears[0]
    inputs = (positive(16, WIDTH),)
    stages = {"alone": (alone, inputs), "both": (model, inputs)}
    made = compile_stages(model, stages, tmp_path)
    assert not any(stage.parameters for stage in made.values())


class Products(torch.nn.Module):
    """``x @ a`` and ``x @ b``, as GPT-2 writes its linears."""

    def __init__(self):
        super().__init__()
        self.a = torch.nn.Parameter(torch.randn(64, 32))
        self.b = torch.nn.Parameter(torch.randn(64, 64))

    def forward(self, x):
        return x @ self.a, x @ self.b


def test_a_weight_that_two_stages_pad_otherwise_is_two_constants(tmp_path):
    """The rows of one token are summed 128 at once, those of a prompt 64."""
    model = Products()
    stages = {
        "prefill": (model, (bf16(128, 64),)),
        "decode": (model, (bf16(1, 64),)),
    }
    made = compile_stages(model, stages, tmp_path, "MXNF4")
    # Each stacks the two.
    assert all(stage.parameters for stage in made.values())


def test_equal_biases_of_two_layers_are_not_stored_again(tmp_path):
    """The biases of both layers are zeros, which count as one constant; the
    second stage finds it in the stack under whatever name."""
    shapes = [(WIDTH, WIDTH), (WIDTH, 128), (WIDTH, 128)]

    class Layers(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = Linears(each, shapes, [True] * 3)
            self.second = Linears(each, shapes, [True] * 3)
            with torch.no_grad():
                for one in (*self.first.linears, *self.second.linears):
                    one.bias.zero_()

        def forward(self, x):
            wide, *others = self.first(x)
            return (*others, *self.second(wide))

    model = Layers()
    stages = {
        "prefill": (model, (positive(16, WIDTH),)),
        "decode": (model, (positive(1, WIDTH),)),
    }
    made = compile_stages(model, stages, tmp_path)
    biases = {path for path in made["decode"].stored if "bias" in path}
    assert biases and biases <= set(made["prefill"].stored)
