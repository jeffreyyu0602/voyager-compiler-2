"""The compiler's targets, a folder each.

``voyager`` and ``trainium`` each hold the target's hooks (``config.py``),
runtime model (``model.py``), planners (``plan/``), op models (``cost/``)
and own builders (``bufferize/``), ``trainium`` also its NKI translation;
the lowering in ``codegen`` is shared by both, and ``Backend``
(``hooks.py``) holds a target's hooks into it.  ``gpu`` holds no runtime
model and runs no tile search: it lowers a quantized graph onto a GPU's
low-precision GEMMs (``inference.py``, ``training.py``).
"""
