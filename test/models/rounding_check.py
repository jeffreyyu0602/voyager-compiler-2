"""Is a difference that the CI finds rounding, or a fault of the compiler?

    python test/models/rounding_check.py RUN LABEL

compiles entry ``LABEL`` of the CI run in folder ``RUN`` again, from this tree.
Each of its programs then runs op by op and as compiled: once in its own dtypes,
once with float64 in the place of bfloat16 and float32.  For each output, and
each input or state that the program writes, it prints the score between the two
(``kernel_check.grade``, the measure of the CI):

    prefill output 0: 0.639, in 64 bits 0

Near zero in 64 bits, the difference is rounding.  Else the compiled program
computes something else.  Three things do so though nothing is wrong, because
the hardware computes them otherwise than the op:

- A flash attention with quantized probabilities (MXINT8) quantizes them by the
  largest score so far, not by that of the whole row.
- If a conv or a GEMM is split over its input channels and its result is rounded
  to a quantized dtype (INT8's int24), each part is rounded.
- An outlier quantize has room for so many outliers in each tile.

What ``transform()`` does is not checked: both runs start behind it.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
from torch.utils._pytree import tree_flatten

from voyager_compiler.codegen.bufferize.kernel_check import grade
from voyager_compiler.codegen.bufferize.rounded_once import (
    rounded_once_kernels,
)
from voyager_compiler.codegen.fusion.handover import FUSED
from voyager_compiler.codegen.ir.compiled import COMPILED, Compiled
from voyager_compiler.driver import preserved

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import compile_model


def run(program, inputs, held, is_wide):
    """What a program gives, and behind it what it leaves in the tensors that it
    may write, which are put back."""
    with preserved(held), rounded_once_kernels():
        outputs = program.run(inputs, is_wide=is_wide)
        return [value.clone() for value in [*outputs, *held]]


def compare(name, graph, inputs, state):
    """Prints the scores of one program, and leaves in its inputs and state what
    it writes there op by op, for the program behind it.

    Args:
        name: Its name.
        graph: Its compiled graph.
        inputs: Its flat inputs.
        state: By name, the buffers that it writes.
    """
    fused = graph.meta[FUSED]
    op_by_op = Compiled(fused.module, fused.dtypes, [], graph)
    compiled = graph.meta[COMPILED]
    held = {
        f"input {i}": value
        for i, value in enumerate(inputs)
        if isinstance(value, torch.Tensor)
    } | state
    narrow, wide = (
        [
            run(program, inputs, held.values(), is_wide)
            for program in (op_by_op, compiled)
        ]
        for is_wide in (False, True)
    )
    outputs = len(narrow[0]) - len(held)
    names = [f"output {i}" for i in range(outputs)] + list(held)
    for value, *results in zip(names, zip(*narrow), zip(*wide)):
        if value in held and is_same(held[value], results[0][0]):
            continue
        scores = [grade(*pair, pair[0].dtype, 0).score for pair in results]
        print(f"{name} {value}: {scores[0]:.3g}, in 64 bits {scores[1]:.3g}")
    for tensor, left in zip(held.values(), narrow[0][outputs:]):
        tensor.copy_(left)


def is_same(before, after):
    """Whether nothing was written; a NaN equals itself."""
    return torch.equal(before.nan_to_num(), after.nan_to_num())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="the folder of a CI run")
    parser.add_argument("label", help="an entry of it")
    args = parser.parse_args()
    entries = json.loads((args.run / "results.json").read_text())
    flags = [f for f in entries[args.label]["argv"][2:] if f != "--debug"]
    with tempfile.TemporaryDirectory() as folder:
        flags[flags.index("--model_output_dir") + 1] = folder
        compiled, _ = compile_model.main(flags)
    for name, graph in compiled.graphs.items():
        inputs, _ = tree_flatten(compiled.program.example_inputs(name))
        compare(name, graph, inputs, compiled.program.state(name))


if __name__ == "__main__":
    main()
