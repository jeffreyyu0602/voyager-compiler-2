"""The keys and values of a head that stay on chip (``planner/attention.md``):
a slot for each block of keys, loaded once for all the rows of the head."""

import math

import pytest
import torch.nn.functional as F
from helpers import accelerator, bf16, compile_model

HEAD = 64


def attention(key_heads, group, tokens, is_causal):
    """An attention of ``group`` query heads on each head of key and value,
    and its inputs."""
    heads = key_heads * group

    def repeated(y):
        y = y[:, :, None].expand(1, key_heads, group, tokens, HEAD)
        return y.reshape(1, heads, tokens, HEAD)

    def attend(query, key, value):
        key, value = repeated(key), repeated(value)
        return F.scaled_dot_product_attention(
            query, key, value, is_causal=is_causal
        )

    shapes = [heads, key_heads, key_heads]
    return attend, tuple(bf16(1, count, tokens, HEAD) for count in shapes)


def bf16_bytes(shape):
    return 2 * math.prod(shape)


def stored_bytes(shape, scheme):
    """Of numbers in bf16, or of codes with a scale of a byte for each 16."""
    count = math.prod(shape)
    return count + count // 16 if scheme == "MXINT8" else 2 * count


def test_the_keys_of_a_head_are_loaded_once(tmp_path):
    """Four query heads share each of two heads of 512 keys: their rows are
    several blocks, and no block loads the keys or the values again. Those of
    the second head wait until the last step of the first has read their slot.
    The kernel moves each operand and the result once, and what a row's maximum
    starts from."""
    model, inputs = attention(2, 4, 512, False)
    run = compile_model(model, inputs, tmp_path, "BF16", check_kernels=True)
    (kernel,) = run.kernels
    assert kernel["grid"][-2] > 1
    query, key, value = (value.shape for value in inputs)
    moved = sum(map(bf16_bytes, (query, key, value, query)))
    first_maximum = bf16_bytes(kernel["tile_sizes"]["m"])
    assert round(kernel["dram_mb"] * 1e6) == moved + first_maximum


@pytest.mark.parametrize("scheme", ["BF16", "MXINT8"])
def test_a_causal_block_of_keys_is_loaded_for_the_first_rows_that_see_it(
    tmp_path, scheme
):
    """Four query heads on two key heads of 512 tokens: a later block of keys
    is loaded, with its scales, when the first rows that see it come, and not
    again for the rows behind them. Beside one block of the mask, the kernel
    moves the query and the result once, and the keys and values of a head once
    for each head that the loop steps over."""
    model, inputs = attention(2, 2, 512, True)
    run = compile_model(model, inputs, tmp_path, scheme, check_kernels=True)
    kernel = run.kernels[-1]
    _, heads, _, blocks_of_keys = kernel["grid"]
    assert blocks_of_keys > 1
    query, key, value = (x.shape for x in inputs)
    of_a_head = sum(stored_bytes(x, scheme) for x in (key, value)) // key[1]
    moved = stored_bytes(query, scheme) + heads * of_a_head + bf16_bytes(query)
    # Its tile has as many rows as keys: one block of the mask serves all.
    rows, keys = kernel["tile_sizes"]["mask"][-2:]
    assert rows == keys
    masks = bf16_bytes(kernel["tile_sizes"]["mask"])
    first_maximum = bf16_bytes(kernel["tile_sizes"]["m"])
    assert round(kernel["dram_mb"] * 1e6) == moved + masks + first_maximum


def test_a_causal_mask_is_loaded_only_where_it_hides_a_key(tmp_path):
    """On a small scratchpad a tile has more rows than keys, and each step loads
    its own block of keys and values. Beside them, a step loads the mask only if
    some of its rows see not all of its keys."""
    model, inputs = attention(2, 2, 512, True)
    small = accelerator("BF16", scratchpad_size=256 * 1024)
    run = compile_model(model, inputs, tmp_path, "BF16", small)
    (kernel,) = run.kernels
    tiles = kernel["tile_sizes"]
    rows, keys = tiles["mask"][-2:]
    assert rows > keys
    steps = [
        (row, key)
        for row in range(0, 512, rows)
        for key in range(0, row + rows, keys)
    ]
    hides = [row < key + keys - 1 for row, key in steps]
    heads = inputs[0].shape[1]
    assert heads * len(steps) == kernel["steps"]
    blocks = len(steps) * (bf16_bytes(tiles["k"]) + bf16_bytes(tiles["v"]))
    masks = hides.count(True) * bf16_bytes(tiles["mask"])
    query_and_result = 2 * bf16_bytes(inputs[0].shape)
    moved = query_and_result + heads * (blocks + masks)
    assert round(kernel["dram_mb"] * 1e6) == moved + bf16_bytes(tiles["m"])
