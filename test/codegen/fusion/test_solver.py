"""Fusion with the solver, ``--exact_fusion`` (``codegen/fusion/README.md``,
2.21 to 2.23)."""

import torch
import torch.nn.functional as F
from helpers import (
    Linears,
    bf16,
    compile_model,
    positive,
)


def test_the_solver_finds_a_better_set_of_kernels(tmp_path):
    """RWKV mixes each row with the one before, in a share of its own for each
    that reads it. All shares read the difference: greedy, which takes the best
    merge first, keeps them with it."""

    def token_shift(x, shares, p, q):
        x = F.layer_norm(x, x.shape[-1:])
        before = torch.cat([torch.zeros_like(x[:1]), x[:-1]])
        first, second, third, last = (x + s * (before - x) for s in shares)
        return first @ p, second, third, last @ q

    shapes = (256, 256), (4, 256), (256, 128), (256, 256)
    inputs = tuple(positive(*shape) for shape in shapes)
    run = compile_model(token_shift, inputs, tmp_path, exact_fusion=True)
    assert [" ".join(ops) for ops in run.ops] == [
        "layer_norm sub",
        "mul add mul_1 add_1 mul_2 add_2 mul_3 add_3 matmul_1",
        "matmul",
    ]


def test_kernels_of_the_solver_do_not_wait_for_each_other(tmp_path):
    """Each product with all that is in its shape would be the best, but then
    both wait for the other one's ``amax``. Greedy does not find these."""

    def f(x, y, p, q):
        a, b = x @ p, y @ q
        return torch.exp(a) * b.amax(-1, True), torch.exp(b) * a.amax(-1, True)

    inputs = tuple(positive(256, 256) / 16 for _ in range(4))
    run = compile_model(f, inputs, tmp_path, exact_fusion=True)
    assert run.ops == [
        ["matmul_1", "amax"],
        ["matmul", "exp", "mul", "exp_1", "amax_1", "mul_1"],
    ]


def test_the_solver_never_ends_worse_than_greedy(tmp_path):
    """With ``exp`` in its kernel the product cuts the outliers so that the
    quantize takes longer than ``exp`` alone saves. What the quantize costs
    beside one product does not hold beside the other."""

    def body(linears, x, y):
        z = linears[0](x)
        return torch.exp(z), z * y

    model = Linears(body, [(4096, 256)])
    inputs = bf16(256, 4096), positive(256, 256)
    greedy, solver = (
        compile_model(
            model,
            inputs,
            tmp_path / str(is_exact),
            "OUTLIERS",
            exact_fusion=is_exact,
            # Where time is nearly all that counts, the longer quantize decides.
            latency_weight=1000,
        ).ops
        for is_exact in (False, True)
    )
    assert solver == greedy


def test_the_solver_prices_a_kernel_beside_those_around_it(tmp_path):
    """What storing ``y - x`` costs depends on who makes the stack: its reader
    or the CPU. One price for both would be that of the thread that asks
    first."""

    def f(x, weight):
        y = x * x
        stack = torch.stack([y - x, x], -1).flatten(-2)
        return y @ weight, torch.sigmoid(stack)

    inputs = positive(64, 256), positive(256, 16)
    run = compile_model(f, inputs, tmp_path, exact_fusion=True)
    assert run.ops == [["mul", "sub", "matmul", "sigmoid"]]
