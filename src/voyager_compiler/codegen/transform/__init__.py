"""The graph passes of ``transform()``, which ``codegen`` exports."""

import torch
from torch.fx.node import has_side_effect

# What runs in a branch or loop may write a cache, so no pass drops one whose
# results nobody reads.
has_side_effect(torch.ops.higher_order.cond)
has_side_effect(torch.ops.higher_order.while_loop)
