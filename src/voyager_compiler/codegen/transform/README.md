# Graph passes of `transform()`

`transform()` rewrites a program's graph before any kernel is chosen
(`pipeline.py` has the order of the passes). What a pass does stands at its
function; this file explains the one that works on all programs of a model at
once.

## Every second element becomes a half (`dim_order.py`)

A copy sends a request for each run of neighbours in memory. A rotary
embedding, `y = x * cos + stack([-x[1::2], x[0::2]], -1).flatten(-2) * sin`,
picks and places single elements, so each costs a request of its own.

**The idea:** nothing says in which order a value lies in memory, as long as all
who read it agree. So the producer writes the elements that are read together
next to each other.

Example, a head of 8 features:

| | The model's order | The new order |
|---|---|---|
| `x`, as the projection writes it | `x0 x1 x2 x3 x4 x5 x6 x7` | `x0 x2 x4 x6 x1 x3 x5 x7` |
| `x[0::2]` | every second element | the first half |
| `x[1::2]` | every second element | the second half |
| `stack([-odd, even], -1).flatten(-2)` | placed in turn | `cat([-odd, even])` |
| the projection's weight, `cos`, `sin`, a norm's weight | as stored | their rows or elements in the new order, at compile time |
| `q @ k.T` | sums over `0 1 2 ... 7` | sums the same products in another order |

It costs nothing at run time: no op that computes is added, and the stack
becomes a plain copy.

**How it goes:**
1. Start at a value that stepped slices read, or at a stack. The elements that
   each slice reads come side by side.
2. Follow the value to all ops that make or read it. Each op says what the order
   means for its other operands and its result: an add wants it on both sides, a
   permute moves it to another dim, a sum over the dim ends it, a product ends
   it if both sides have it.
3. A cache that such a value is written into takes the order too, in every
   program of the model.
4. An operand from outside is picked anew if that moves no single element: a
   constant, a repeat, a stack, or a cat of these.
5. If all ops agree, the graph is rewritten. If one cannot take the order, or a
   program's input or output would change, nothing is.

**What it takes care of:**
- **Blocks with a scale each** keep their elements, so no value changes. A head
  of 8 in blocks of 4 lies as `x0 x2 x1 x3  x4 x6 x5 x7`, and a slice reads one
  run of each block.
- **Nothing is computed twice.** A table that others read too takes the order
  with all its readers; it is made anew only if nothing else reads it.

## One quantize for the cuts of a value (`quant_folding.py`)

A quantize moves up to the op that makes its input, but not over a cut of a
value that others read: it would quantize their parts too. The exception: if all
readers of the value are cuts that together keep each element once, and each is
read by a like quantize, the value is quantized once where it is made, and on
each piece of a cat on the way there, and the cuts read the result. A per-tensor
scale is a tensor with one number for each row, as a unit spreads a value over
the last dim only, so the quantize stays below a view above which a row would
have several. Trailing dims over which the scale does not change count as one
long row: 16 heads of 72 with one scale are a row of 1,152, which is whole
vectors where 72 is not. The scales keep the numbers and the dtype of the cuts'
own, and a cast behind the quantize gives its codes the value's dtype where the
scales have more bits.

Such a scale is an operand that follows the value's rows: where a pad grows the
value and its crop goes behind the quantize, the scale gets a 1 for each row
that was added, which no kept element reads. A quantize that would fold into a
cache stays ahead of it if it has a scale for each position.

A target multiplies by the reciprocal of one number, which the compiler takes.
Its transform does the same for a tensor of scales
(`scale_by_reciprocals_ahead_of_quantizes`): a product with the stored
reciprocals, `1 / s` rounded once to the dtype in which the target holds one
(Voyager the value's, Trainium float32), and a quantize by 1. The cuts then get
the codes that their own quantizes gave.

A block-scaled quantize (`quantize_mx`) is joined the same way if the blocks of
all cuts lie along the same axes of the value, so that none crosses a cut: one
op then gives the same codes and scales. The cuts read its codes, and its scales
reach each reader through a copy of the cuts, relayouts and cats in between. It
stays below a relayout that splits a block, and below a cat with a block across
a seam.
