"""A convolution's gradients, a transposed convolution and a max pool's gradient
as what the units run: convs, GEMMs over patches (``im2col``), and sums.

Each function here is a decomposition (``lowering_decompositions``) of the op it
is named after, over two spatial dims; the ops of one dim have a row in front.
"""

import itertools

import torch
import torch.nn.functional as F


def _pairs(*sizes):
    """Each list of sizes by rows and columns; one size counts for both."""
    return [list(size) * 2 if len(size) == 1 else list(size) for size in sizes]


def _spread(x, stride, size):
    """Put the elements of ``[batch, channels, rows, columns]`` ``stride``
    apart, zeros between them, in an image of ``size``."""
    batch, channels, *shape = x.shape
    if list(stride) != [1, 1]:
        rows, columns = shape
        x = x.reshape(batch, channels, rows, 1, columns, 1)
        x = F.pad(x, (0, stride[1] - 1, 0, 0, 0, stride[0] - 1))
        shape = [rows * stride[0], columns * stride[1]]
        x = x.reshape(batch, channels, *shape)
    return _placed(x, (0, 0), size)


def _placed(x, start, size):
    """An image of ``size`` with ``x`` in it from ``start`` on, zeros around it,
    and without what lies outside."""
    before = list(start)
    behind = [
        total - first - held
        for total, first, held in zip(size, start, x.shape[2:])
    ]
    if not any(before + behind):
        return x
    return F.pad(x, (before[1], behind[1], before[0], behind[0]))


def _window_counts(size, kernel, stride, padding, dilation):
    """How many windows an image of ``size`` has, by rows and columns."""
    return [
        (n + 2 * p - d * (k - 1) - 1) // s + 1
        for n, k, s, p, d in zip(size, kernel, stride, padding, dilation)
    ]


def _meets(kernel, stride) -> bool:
    """Whether patches of ``kernel`` elements, ``stride`` apart, overlap."""
    return any(size > step for size, step in zip(kernel, stride))


def _sum_patches(patches, size, stride, padding, dilation):
    """Sum patches where they overlap in the image they were taken from.

    Args:
        patches: ``[batch, channels, kernel rows, kernel columns, rows,
            columns]``, a patch for each window position.
        size: The rows and columns of the image.
        stride: How far apart the patches lie.
        padding: How far the first one starts outside the image.
        dilation: How far apart the elements of a patch lie.

    Returns:
        ``[batch, channels, *size]``.
    """
    batch, channels, *kernel, rows, columns = patches.shape
    if not _meets(kernel, stride) and dilation == [1, 1]:
        image = patches.permute(0, 1, 4, 2, 5, 3)
        gaps = [step - held for step, held in zip(stride, kernel)]
        if any(gaps):
            image = F.pad(image, (0, gaps[1], 0, 0, 0, gaps[0]))
        shape = (rows * stride[0], columns * stride[1])
        image = image.reshape(batch, channels, *shape)
        return _placed(image, [-pad for pad in padding], size)
    total = None
    spread = [(n - 1) * s + 1 for n, s in zip((rows, columns), stride)]
    for tap in itertools.product(*map(range, kernel)):
        start = [t * d - p for t, d, p in zip(tap, dilation, padding)]
        if any(
            first >= extent or first + held <= 0
            for first, held, extent in zip(start, spread, size)
        ):
            # Every window has this element in the padding.
            continue
        part = _spread(patches[:, :, tap[0], tap[1]], stride, spread)
        part = _placed(part, start, size)
        total = part if total is None else total + part
    return total


def col2im(x, output_size, kernel_size, dilation, padding, stride):
    """The patches in the columns of ``x`` summed where they overlap."""
    if x.ndim != 3:
        return NotImplemented
    kernel, dilation, padding, stride = _pairs(
        kernel_size, dilation, padding, stride
    )
    counts = _window_counts(output_size, kernel, stride, padding, dilation)
    patches = x.reshape(x.shape[0], -1, *kernel, *counts)
    return _sum_patches(patches, output_size, stride, padding, dilation)


def _transposed_conv2d(x, weight, size, stride, padding, dilation, groups):
    """A transposed conv without a bias, whose result has ``size`` rows and
    columns: a conv over ``x`` spread by the stride, with the kernel reversed.
    Where no patches overlap each element of ``x`` makes one by itself."""
    channels, _, *kernel = weight.shape
    if groups == 1 and dilation == [1, 1] and not _meets(kernel, stride):
        taps = weight.permute(1, 2, 3, 0).reshape(-1, channels, 1, 1)
        patches = F.conv2d(x, taps)
        patches = patches.reshape(x.shape[0], -1, *kernel, *x.shape[2:])
        return _sum_patches(patches, size, stride, padding, dilation)
    reach = [step * (taps - 1) for step, taps in zip(dilation, kernel)]
    # What the windows of the conv leave of the image, its own padding taken.
    around = [max(r - p, 0) for r, p in zip(reach, padding)]
    cut = [max(p - r, 0) for r, p in zip(reach, padding)]
    spread = [
        total + 2 * c + r - 2 * a
        for total, c, r, a in zip(size, cut, reach, around)
    ]
    weight = weight.reshape(groups, channels // groups, -1, *kernel)
    weight = weight.transpose(1, 2).flatten(0, 1).flip((2, 3))
    image = F.conv2d(
        _spread(x, stride, spread),
        weight,
        padding=around,
        dilation=dilation,
        groups=groups,
    )
    return _placed(image, [-c for c in cut], size)


def _weight_gradient(grad, x, kernel, stride, padding, dilation, groups):
    """The gradient of a conv's weight: each output pixel's gradient times the
    patch of ``x`` it was made from, summed over the pixels."""
    batch, features = grad.shape[:2]
    grad = grad.reshape(batch, groups, features // groups, -1)
    patches = F.unfold(x, kernel, dilation, padding, stride)
    patches = patches.reshape(batch, groups, -1, patches.shape[-1])
    grad = grad.permute(1, 2, 0, 3).flatten(2)
    patches = patches.permute(1, 0, 3, 2).flatten(1, 2)
    if groups == 1:
        grad, patches = grad.flatten(0, 1), patches.flatten(0, 1)
    return (grad @ patches).reshape(features, x.shape[1] // groups, *kernel)


def convolution_backward(
    grad,
    x,
    weight,
    bias_sizes,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    output_mask,
):
    """The gradients of a convolution's input, weight and bias, those that
    ``output_mask`` names.  A conv over three dims is not written so."""
    spatial = x.ndim - 2
    if spatial > 2:
        return NotImplemented
    by_bias = grad.sum((0, *range(2, grad.ndim))) if output_mask[2] else None
    if spatial == 1:
        grad, x, weight = (t.unsqueeze(2) for t in (grad, x, weight))
        stride, padding, dilation = (
            [first, *size]
            for first, size in ((1, stride), (0, padding), (1, dilation))
        )
    window = _pairs(stride, padding, dilation)
    kernel, size = list(weight.shape[2:]), x.shape[2:]
    by_input = by_weight = None
    if transposed:
        # It is the gradient of the conv from its result to its input, whose
        # last windows may lie in the output padding.
        if output_mask[0]:
            by_input = F.conv2d(grad, weight, None, *window, groups)
            by_input = _placed(by_input, (0, 0), size)
        counts = _window_counts(grad.shape[2:], kernel, *window)
        grad, x = _placed(x, (0, 0), counts), grad
    elif output_mask[0]:
        by_input = _transposed_conv2d(grad, weight, size, *window, groups)
    if output_mask[1]:
        by_weight = _weight_gradient(grad, x, kernel, *window, groups)
    if spatial == 1:
        by_input, by_weight = (
            None if t is None else t.squeeze(2) for t in (by_input, by_weight)
        )
    return by_input, by_weight, by_bias


def transposed_convolution(
    x,
    weight,
    bias,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
):
    """A transposed ``convolution`` over rows and columns; no other is
    written so."""
    if not transposed or x.ndim != 4:
        return NotImplemented
    stride, padding, dilation, more = _pairs(
        stride, padding, dilation, output_padding
    )
    size = [
        (n - 1) * s - 2 * p + d * (k - 1) + 1 + extra
        for n, s, p, d, k, extra in zip(
            x.shape[2:], stride, padding, dilation, weight.shape[2:], more
        )
    ]
    y = _transposed_conv2d(x, weight, size, stride, padding, dilation, groups)
    return y if bias is None else y + bias.reshape(-1, 1, 1)


def max_pool2d_with_indices_backward(
    grad,
    x,
    kernel_size,
    stride,
    padding,
    dilation,
    ceil_mode,
    indices,
):
    """The gradient of a max pool's input: each output pixel's gradient at the
    first largest element of its patch.  What holds the largest one is 1 in
    ``largest``, else 0, and of these the first has none ahead of it.  One of
    an image without a batch is not written so."""
    if x.ndim != 4:
        return NotImplemented
    kernel, stride, padding, dilation = _pairs(
        kernel_size, stride or kernel_size, padding, dilation
    )
    batch, channels, *counts = grad.shape
    reach = [
        (n - 1) * s + d * (k - 1) + 1 - p
        for n, s, d, k, p in zip(counts, stride, dilation, kernel, padding)
    ]
    edges = zip(padding, reach, x.shape[2:])
    pad = [(before, end - size) for before, end, size in edges]
    image = F.pad(x, (*pad[1], *pad[0]), value=-torch.inf)
    patches = F.unfold(image, kernel, dilation, 0, stride)
    patches = patches.reshape(batch, channels, -1, *counts)
    below = patches.amax(2, keepdim=True) - patches
    # At least 1 for any positive number, a subnormal one too.
    scale = 1 / torch.finfo(x.dtype).tiny
    largest = F.relu(1 - below * scale * scale)
    first = F.relu(2 * largest - largest.cumsum(2))
    patches = (first * grad[:, :, None]).reshape(
        batch, channels, *kernel, *counts
    )
    return _sum_patches(patches, x.shape[2:], stride, padding, dilation)
