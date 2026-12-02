"""The prior-work benchmark kernels codex measured on Trn2
(``compile_model.py kernels --kernel <name> --model_dtype float32``),
each compiled unquantized as a model of its own.

The kernels and shapes are codex's (``voyager-compiler-trainium-isa-10-09``
docs), all FP32 there:

- ``layernorm``: a LayerNorm over ``[4096, 8192]``.
- ``swiglu``: ``down(silu(gate(x)) * up(x))``, ``x`` ``[4096, 1024]``, 3072
  hidden.
- ``bmm_softmax``: ``softmax(q @ k)`` over the last dim, ``q`` ``[16, 4096,
  64]``, ``k`` ``[16, 64, 4096]``.
- ``gemm128``, ``gemm256``, ``gemm512``: ``a @ b`` of two inputs, ``M x N x
  K`` 128 x 128 x 128, 256 x 256 x 256 and 512 x 256 x 512.
- ``maxpool``: a 3 x 3 max pool, stride 1 and no padding, over ``[1, 1,
  4096, 4096]``.
- ``add_rmsnorm_matmul``: ``rms_norm(x + res) @ W``, ``x`` and ``res``
  ``[4096, 1024]``, ``W`` ``[1024, 2048]``.
- ``matmul_add_rmsnorm``: ``rms_norm(x @ W + res)``, ``x`` and ``res``
  ``[4096, 2048]``, ``W`` ``[2048, 2048]``.

In the two RMS norm chains the norm's eps is 1e-5, ``x`` and ``res`` are
inputs, and the norm's weight and ``W`` are parameters.  Grouping
(``fuse_kernels``, the target's own rules) decides which of the add, the
norm and the GEMM share a kernel.

``rmsnorm``, an RMSNorm (eps 1e-5) over ``[4096, 8192]``, is not codex's:
it is the ``layernorm`` kernel's shape for the norm Llama uses.
"""

import torch
import torch.nn.functional as F

from voyager_compiler import Program, Stage
from voyager_compiler.cli_args import model_dtype
from voyager_compiler.driver import Family

# The RMS norms' eps.
RMS_NORM_EPS = 1e-5


class LayerNorm(torch.nn.Module):
    def __init__(self, features=8192):
        super().__init__()
        self.norm = torch.nn.LayerNorm(features)
        with torch.no_grad():
            self.norm.weight.normal_(1.0, 0.1)
            self.norm.bias.normal_(0.0, 0.1)

    def forward(self, x):
        return self.norm(x)


class RMSNorm(torch.nn.Module):
    def __init__(self, features=8192):
        super().__init__()
        self.norm = torch.nn.RMSNorm(features, eps=RMS_NORM_EPS)
        with torch.no_grad():
            self.norm.weight.normal_(1.0, 0.1)

    def forward(self, x):
        return self.norm(x)


class SwiGLU(torch.nn.Module):
    def __init__(self, hidden=1024, inner=3072):
        super().__init__()
        self.gate = torch.nn.Linear(hidden, inner, bias=False)
        self.up = torch.nn.Linear(hidden, inner, bias=False)
        self.down = torch.nn.Linear(inner, hidden, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class BmmSoftmax(torch.nn.Module):
    def forward(self, q, k):
        return torch.softmax(q @ k, dim=-1)


class Matmul(torch.nn.Module):
    def forward(self, a, b):
        return a @ b


class MaxPool(torch.nn.Module):
    def forward(self, x):
        return F.max_pool2d(x, 3, 1)


class AddRmsNormMatmul(torch.nn.Module):
    def __init__(self, features=1024, out_features=2048):
        super().__init__()
        self.norm = torch.nn.RMSNorm(features, eps=RMS_NORM_EPS)
        self.weight = torch.nn.Parameter(
            torch.randn(features, out_features) / features**0.5
        )
        with torch.no_grad():
            self.norm.weight.normal_(1.0, 0.1)

    def forward(self, x, res):
        return self.norm(x + res) @ self.weight


class MatmulAddRmsNorm(torch.nn.Module):
    def __init__(self, in_features=2048, features=2048):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(in_features, features) / in_features**0.5
        )
        self.norm = torch.nn.RMSNorm(features, eps=RMS_NORM_EPS)
        with torch.no_grad():
            self.norm.weight.normal_(1.0, 0.1)

    def forward(self, x, res):
        return self.norm(x @ self.weight + res)


# Each kernel and its inputs' shapes.
KERNELS = {
    "layernorm": (LayerNorm, [(4096, 8192)]),
    "rmsnorm": (RMSNorm, [(4096, 8192)]),
    "swiglu": (SwiGLU, [(4096, 1024)]),
    "bmm_softmax": (BmmSoftmax, [(16, 4096, 64), (16, 64, 4096)]),
    "gemm128": (Matmul, [(128, 128), (128, 128)]),
    "gemm256": (Matmul, [(256, 256), (256, 256)]),
    "gemm512": (Matmul, [(512, 512), (512, 256)]),
    "maxpool": (MaxPool, [(1, 1, 4096, 4096)]),
    "add_rmsnorm_matmul": (AddRmsNormMatmul, [(4096, 1024), (4096, 1024)]),
    "matmul_add_rmsnorm": (MatmulAddRmsNorm, [(4096, 2048), (4096, 2048)]),
}


class Kernel(Family):
    """One benchmark kernel as one stage, ``"inference"``, quantized as the
    quantizer says (the benchmarks give no spec)."""

    stages = ("inference",)

    @staticmethod
    def add_args(parser):
        parser.add_argument("--kernel", choices=KERNELS, required=True)

    def __init__(self, args, config):
        super().__init__(args, config)
        dtype = model_dtype(args)
        module, shapes = KERNELS[args.kernel]
        self.model = module().to(dtype).eval()
        self.example = tuple(torch.randn(s, dtype=dtype) for s in shapes)

    def program(self, quantizer, names):
        return Program(
            self.model,
            quantizer,
            {"inference": Stage(self.model, self.example)},
            config=self.config,
            model_dtype=model_dtype(self.args),
        )

    def calibration(self, names):
        """The kernel on its example inputs."""
        return [[("inference", self.example, {})]]


FAMILY = Kernel
