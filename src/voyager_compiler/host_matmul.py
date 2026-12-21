"""Voyager host matrix products and convolutions on CPUs without BF16."""

from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock

import torch

# Install only the functional CPU kernels. PyTorch decomposes linear and
# matmul to these. Grouped products also take integer offsets.
_PRODUCTS = {
    "mm": 2,
    "bmm": 2,
    "addmm": 3,
    "baddbmm": 3,
    "addbmm": 3,
    "mv": 2,
    "addmv": 3,
    "_grouped_mm": 2,
    # Convolution calls native GEMM without going through aten.mm. The
    # first three arguments are input, weight and an optional bias.
    "convolution": 3,
}
_enabled = ContextVar("voyager_host_fp32", default=False)
_registration = RLock()


def _needs_fp32():
    caps = torch.cpu.get_capabilities()
    if caps.get("architecture") == "x86_64":
        return not (caps.get("avx512_bf16") or caps.get("amx_bf16"))
    if caps.get("architecture") == "aarch64":
        return not (caps.get("bf16") or caps.get("sve_bf16"))
    return False


def _product(op, count):
    original = torch.library.get_kernel(op, "CPU")
    convolution = op is torch.ops.aten.convolution.default

    def run(keys, *args, **kwargs):
        operands = args[:count]
        # Leave explicit grouped output dtypes and biases to PyTorch.
        if (
            not _enabled.get()
            or len(operands) != count
            or (convolution and operands[0].numel() == 0)
            or any(
                x is not None and x.dtype != torch.bfloat16 for x in operands
            )
            or (
                op is torch.ops.aten._grouped_mm.default
                and any(x is not None for x in args[3:])
            )
        ):
            return original.call_boxed(keys, *args, **kwargs)
        widened = tuple(None if x is None else x.float() for x in operands)
        result = original.call_boxed(keys, *widened, *args[count:], **kwargs)
        if convolution and operands[0].ndim == 5:
            # BF16 and FP32 can select different 3D convolution layouts.
            # Use the same backend query as PyTorch's FakeTensor path.
            backend = torch._C._select_conv_backend(*args, **kwargs)
            layout = torch._C._conv_determine_backend_memory_format(
                operands[0], operands[1], backend
            )
            return result.bfloat16(memory_format=layout)
        return result.bfloat16()

    return run


@contextmanager
def host_matmuls(target, precision="auto"):
    """Accelerate BF16 products during a Voyager compile, including setup.

    Override the CPU kernels below tracing and autograd. Each operation
    returns BF16, though the FP32 computation can change rounding. Nested
    debug kernels that use FP64 take precedence. Registration is process
    wide, so forward calls from unrelated threads to the original kernels.
    """
    if (
        target != "voyager"
        or precision == "bf16"
        or (precision == "auto" and not _needs_fp32())
        or _enabled.get()
    ):
        yield
        return
    with _registration:
        library = torch.library.Library("aten", "IMPL")
        try:
            for name, count in _PRODUCTS.items():
                op = getattr(torch.ops.aten, name).default
                library.impl(op, _product(op, count), "CPU", with_keyset=True)
            token = _enabled.set(True)
            try:
                yield
            finally:
                _enabled.reset(token)
        finally:
            library._destroy()
