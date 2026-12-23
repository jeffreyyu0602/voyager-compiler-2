"""Target hooks for shared FX lowering.

Voyager uses a Rust planner, cost model and program backend. Trainium
provides its own planners and NKI writer. The GPU target lowers the graph
to low-precision tensor operations.
"""
