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
