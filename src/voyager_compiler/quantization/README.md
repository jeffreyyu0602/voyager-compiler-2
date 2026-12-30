# Quantization

This package quantizes a model for the Voyager Compiler. It chooses a
number format for each tensor, simulates that format while the model is
calibrated or trained, and then rewrites the graph so the quantization is
real. The converted graph is what `transform()` and `compile()` take.

It works on FX graphs captured with PyTorch 2 Export (PT2E) and follows
PT2E's flow: annotate, prepare, calibrate, convert. It adds its own number
formats and fake quants, quantized training, and quantization of several
graphs that share one model's weights.

## Overview

A **spec** names a number format and how its scale is chosen. A **fake
quant** rounds a tensor to that format and returns it in the model's own
dtype, so the rest of the graph runs unchanged. A prepared graph holds
fake quants; a converted graph holds quantized tensors and the ops that
produce and consume them.

### Specs

A spec is a comma-separated string: the dtype, then `key=value` fields.

```
int8,qs=microscaling,bs=16,pot=1
```

reads as int8 values, one scale per block of 16 elements (microscaling),
each scale a power of two. Other fields set the axis (`ax`), the scale
dtype (`scale`), the amax history length (`ahl`), stochastic rounding
(`sr`), a global scale (`gs`) and outliers (`othr`, `opct`).
`QuantizationSpec.from_str` parses the string (`qspec.py`).

The dtypes are integers (`int<N>`, `uint<N>`), minifloats
(`fp<B>_e<X>m<Y>`), posits (`posit<N>_<es>`) and lookup tables
(`lut<I>_to_<E>`: `I`-bit indices into `2**I` entries of dtype `E`, the
entries seeded with NormalFloat), one `QuantizedDtype` class per kind in
`dtypes.py`; `parse_dtype` turns a name into one of them, or into a PyTorch
dtype, which is never quantized. Each class owns its width, its range and
its map: a 65,536-entry table that maps each bfloat16 bit pattern to its
rounded value (`quantization_map`). Rounding to any format is then one
gather, and a new format needs only a class that fills the table, with its
rounding beside it.

The schemes are a direct cast with no scale, per-tensor and per-channel
symmetric scales, microscaling, and group-wise affine (a scale and zero
point per block).

### Prepare and calibrate

A quantizer decides which operands get which spec.
`get_default_quantizer` builds one from spec strings for activations,
weights, biases and errors (gradients); it annotates conv2d, linear,
matmul, the GEMMs of a mixture's experts and attention, and under
microscaling it sets each operand's blocks along its GEMM's contraction
axis. PyTorch's fused attention has a scheme under microscaling only;
under any other, the driver first writes it as its two matmuls and the
softmax, which get theirs, unless it is too small for the array. The
quantizer (`quantizer/xnnpack_quantizer.py`) can also select nodes by
module type, module name, or module name and call order.

`prepare_pt2e` exports the model if needed and inserts a fake-quant module
on each annotated edge; readers of one tensor with equal specs share one.

Calibration runs the prepared graph on data. A per-tensor or per-channel
fake quant keeps the amaxes (largest magnitudes) of its last `ahl` inputs
and scales by their maximum. This is delayed scaling: a call uses the
scale of the calls before it, so calibration needs at least two rounds. A
block scheme computes each block's scale from that call's values and
keeps nothing.

### Convert

`convert_pt2e` replaces every fake quant with `quantized_ops` ops, the ops
the hardware runs. A weight is quantized once, at convert time, and stored
quantized. An activation gets a quantize node in the graph. Under a
per-tensor scheme the GEMM's result gets a dequantize by the product of
its operands' scales; under microscaling the GEMM becomes its `_mx` twin,
which takes the block scales. Each quantized node records its storage
dtype in `meta["dtype"]`. Convert warns about a per-tensor or
per-channel scale that never saw data (it is still the initial 1.0) and
converts anyway, so calibrate such a graph on more batches first. It
refuses, before changing anything, an outlier filter whose threshold was
never calibrated.

### An example

```python
quantizer = get_default_quantizer(
    input_activation="int8,qs=microscaling,bs=16,pot=1",
    weight="int8,qs=microscaling,bs=16,pot=1",
)
model = prepare_pt2e(model, quantizer, (x,))
for batch in calibration:
    model(batch)
convert_pt2e(model)
```

For a model `y = linear(x, W)`, the prepared graph reads:

```
x_fq = activation_post_process_0(x)    # MXFakeQuantize
W_fq = activation_post_process_1(W)    # MXFakeQuantize
y    = aten.linear(x_fq, W_fq)
```

and the converted graph:

```
x_scale, x_q = quantized_ops.quantize_mx(x, qmap, [-1], 16, 127.0, True)
y = quantized_ops.linear_mx(x_q, W_int8, input_scale=x_scale,
                            weight_scale=W_scale, block_size=16)
```

`W_int8` and `W_scale` are buffers computed at convert time. `x_q` and
`W_int8` carry `meta["dtype"] = "int8"` and the two scales `"fp8_e8m0"`.

### Training

`prepare_qat_pt2e` prepares a graph exported in training mode for
quantization-aware training (QAT): the forward pass is quantized, and each
conv followed by a batch norm is rewritten to simulate the fold that
`convert_pt2e` later performs.

`prepare_training` quantizes the backward pass too. It captures
AOTAutograd's joint forward-backward graph (`capture_training`), tags each
GEMM operand as an activation, a weight or an error, and lets the
quantizer give each its type's spec. For the compiler, `gradient_program`
and `update_program` turn a step into two graphs whose fake quants are
lowered as convert lowers them, except that a weight, which changes every
step, is quantized in the graph. `gradient_program` takes a `rewrite` that
runs ahead of that lowering: a backend's form of an attention and its
backward. `TrainingStep` runs a step eagerly or under `torch.compile`.

### Several graphs from one model

A language model is compiled as several graphs, such as prefill and
decode, that read the same weights and caches. `Program`
(`voyager_compiler/program.py`, above this package) exports each named
`Stage`, and optionally the training graphs, from one model and prepares
them with the functions here. `share_fake_quants` (`sharing.py`) makes the
fake quants that guard one operand in different graphs one module,
matching them by what they guard rather than by name, since PT2E numbers
fake quants in annotation order. Calibrating one graph then calibrates
all of them. `Program.convert` converts the graphs together, so a shared
weight is quantized once and a buffer one graph writes, such as a KV
cache, is the tensor the next reads.

### Codebooks and GPTQ

`fit_codebooks` (`codebook_optimizer.py`) fits a lookup table's levels
to the block-scaled values it will quantize: it bins every element,
weighted by the energy of the GEMM operand it meets (or a Fisher
estimate), solves for the least weighted squared error exactly by dynamic
programming, and writes the levels into the fake quant's table.
`CodebookRefitter` refits them during training. `gptq` compensates
weights against the deployed microscaling grid, quantizing each block of
input channels against the scale the hardware would compute and carrying
the error into the columns not yet quantized.

## Internal structure

A fake quant is a module that holds its state and calls one custom op in
`torch.ops.quantization`. The op has a reference implementation, a fake
implementation for tracing and a straight-through backward, and on CUDA
it can run a Triton kernel. The hardware's own ops live apart, in
`quantized_ops`, and replace the fake quants at convert.

### The fake-quant module

The module (`fake_quantize.py`) holds what persists between calls: the
dtype's lookup table, the scale and amax history of delayed scaling, a
calibrated outlier threshold, the Hadamard matrix of a random Hadamard
transform (a fixed rotation applied before quantizing to spread outliers),
and the switches that turn observing and fake quantization on or off. Its
`forward` reads that state, updates it when observing, and calls the op.

One class serves each scheme: `DirectCastFakeQuantize`,
`FusedAmaxObsFakeQuantize` (per-tensor and per-channel),
`MXFakeQuantize` and `GroupWiseAffineFakeQuantize` (`fake_quantize_class`
picks one for a spec). As an `nn.Module`, it travels in the model's state
dict and PT2E inserts it as a node. Steps that depend on its state stay
in it: the outlier filter zeroes the elements above the module's
threshold before the op and restores them after.

### The fake-quant op

`ops.py` defines the arithmetic as custom ops: `fake_quant` (a scale per
tensor or channel), `group_wise_affine_fake_quant` and `mx_fake_quant`,
and two calibration ops, `hadamard_amax` and `bin_blocks` (the codebook
fit's histogram pass). A custom op is one node with a fixed signature to
`export`, AOTAutograd and `torch.compile`, so a captured graph shows
`quantization.mx_fake_quant`, not the dozens of tensor ops inside it.

Each op has three parts:

- **A reference**, written in torch ops. It is the op's CPU kernel and the
  oracle the CUDA kernel is tested against.
- **A fake implementation**, which gives output shapes and dtypes during
  tracing. The fake quants are `triton_op`s, whose bodies are traced
  directly; `bin_blocks` registers one explicitly.
- **A straight-through backward**, registered with `register_autograd`:
  the input's gradient is the output's gradient, unchanged, which is the
  usual estimator for rounding.

`mx_fake_quant` can also take the Hadamard matrix and rotate inside, so
rotation and rounding run as one kernel with a straight-through backward.
The module hands it the matrix when the kernel takes the call; otherwise
the module rotates around the op, and autograd differentiates the
rotation.

### The Triton kernel

`kernels.py` holds Triton kernels for `mx_fake_quant`, `hadamard_amax`
and `bin_blocks`; `mx_fake_quant`'s repeats the reference's roundings op
for op, so its output is bit-identical. A predicate
(`mx_fake_quant_supported`) says which calls a kernel computes, and the op
picks the kernel or the reference in its body; `bin_blocks` registers its
kernel as the op's CUDA implementation. `fake_quant` and
`group_wise_affine_fake_quant` run their references compiled on CUDA.
Without Triton every call runs the reference.

The split puts each concern in one place: a new scheme or state change
touches the module, a change in numerics touches the reference, and a
speedup touches only a kernel, which is checked against the reference.

### `quantized_ops`

`voyager_compiler/ops/` defines the `quantized_ops` library: the ops
Voyager and Trainium run. They are `quantize`, `dequantize`,
`quantize_affine`, `quantize_mx`, `quantize_mx_outlier` (microscaling
with outliers split off into a sparse matrix), the GEMM and attention
twins that read microscaling operands (`linear_mx`, `matmul_mx`,
`conv2d_mx`, `grouped_mm_mx`, `sdpa_mx`) and the sparse product
`spmm_csr`. `convert_pt2e` and the training lowering emit them in place
of the fake quants. Each has a torch implementation, so a converted
graph runs on CPU or GPU and can be compared with the prepared graph.
The fake quants' references call the same functions (`quantize_mx`,
`calculate_mx_qparam`, `hadamard_rotate`), so simulation and deployment
round alike.

## Files

| File | Holds |
|---|---|
| `qspec.py` | The spec-string parser |
| `quantizer/` | `QuantizationSpec`; the quantizer and its annotators |
| `fake_quantize.py` | The fake-quant modules and the dtype tables |
| `ops.py` | `torch.ops.quantization.*` |
| `kernels.py` | The Triton kernels behind those ops on CUDA |
| `dtypes.py` | The dtype classes and their rounding (minifloat, posit, NormalFloat) |
| `quantize_pt2e.py` | Prepare, convert, QAT, weight freezing |
| `training.py` | Quantized training on the joint graph |
| `../program.py` | `Program` and `Stage` |
| `sharing.py` | Matching fake quants across graphs |
| `codebook_optimizer.py` | Lookup-table fitting |
| `gptq.py` | GPTQ on the microscaling grid |
