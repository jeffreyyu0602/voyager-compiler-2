"""What fusion does when a kernel that has a plan cannot be written."""

import json
import re

import pytest
import torch
from helpers import FUSED, Function, bf16, compile_model
from voyager_compiler import _native
from voyager_compiler.backend.trainium import compile as trainium
from voyager_compiler.backend.trainium.config import TRN2
from voyager_compiler.backend.voyager import emit

CONFIGS = {"Voyager": (emit, None), "Trainium": (trainium, TRN2)}


@pytest.fixture(params=CONFIGS)
def cannot_write(request, monkeypatch):
    """Has a backend stop at a kernel that holds ops of all these kinds."""
    backend, config = CONFIGS[request.param]
    write_kernels = backend.write_kernels

    def install(*kinds):
        def write(fused, directory, options):
            write_kernels(fused, directory, options)
            for kernel in json.loads(fused.report):
                ops = kernel["ops"]
                if all(any(kind in op for op in ops) for kind in kinds):
                    why = kernel["name"] + ": not built"
                    raise _native.KernelError(why, kernel["name"])

        monkeypatch.setattr(backend, "write_kernels", write)
        return config

    return install


def layers(x, *weights):
    for weight in weights:
        x = torch.relu(x @ weight) + 1
    return x


SHAPES = [(64, 64)] * 3


def test_ops_of_an_unwritable_kernel_are_fused_otherwise(
    tmp_path, cannot_write
):
    config = cannot_write("matmul", "relu")
    model, inputs = Function(layers, *SHAPES), (bf16(128, 64),)
    run = compile_model(model, inputs, tmp_path, config=config, otherwise=True)
    assert not any({"matmul", "relu"} <= set(kernel) for kernel in run.ops)
    # What one layer showed holds for the others too.
    refused = run.graph_module.meta[FUSED].warnings
    refused = [re.sub(r"_\d+\b", "", text.split(":")[0]) for text in refused]
    assert len(refused) == len(set(refused))


def test_the_cpu_runs_an_op_that_no_kernel_can_be_written_for(
    tmp_path, cannot_write
):
    """An op alone has no other kernel, so the CPU takes it."""
    config = cannot_write("relu")
    model, inputs = Function(layers, *SHAPES), (bf16(128, 64),)
    options = dict(config=config, on_cpu=["relu"] * 3, otherwise=True)
    run = compile_model(model, inputs, tmp_path, **options)
    assert not any("relu" in kernel for kernel in run.ops)
