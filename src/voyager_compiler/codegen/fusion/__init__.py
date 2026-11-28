"""Op fusion, the first step of ``compile()``: ``kernel_fusion`` groups the
graph's ops into kernels and asks the tile search for each one's tiling, and
``kernel_table`` lists the kernels it decided.  Callers import the modules.
"""
