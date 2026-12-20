"""Voyager's output of a compiled program (``Backend.emit``): its memory
plan, the sync pass and the ``voyager`` IR (``model.txt``).
"""

import os

from google.protobuf import text_format

from voyager_compiler.timing import timed
from voyager_compiler.codegen.emit import (
    flush_tensor_files,
    gen_code_bufferized,
    print_bufferized_graph,
    print_layer_table,
)
from voyager_compiler.codegen.memory_planning import plan_memory
from voyager_compiler.codegen.sync import check_synchronization, synchronize
from voyager_compiler.shape_prop import fake_like


def emit(
    model,
    config,
    flat_args,
    output_dir,
    *,
    install_constants,
    planned,
    stored,
    dump_tensors,
    check_sync,
):
    """Plan ``model``'s memory, synchronize its dispatches, check that
    synchronization by running the program (``check_synchronization``) and
    write the IR.

    Writes ``model.txt`` (the IR as text), ``layers.txt`` (a table of its
    layers) and ``bufferized_pre_sync.log`` (the bufferized graph before the
    sync pass) to ``output_dir``.  The memory plan is left as
    ``model.meta["memory_plan"]`` (``MemoryPlan``).

    Args:
        model: The bufferized graph ``compile()`` built.
        config: The accelerator's ``AcceleratorConfig``.
        flat_args: The flat inputs ``model`` runs on.
        output_dir: The directory the files are written to.
        install_constants: Computes and installs ``model``'s deferred
            constants (``pipeline.install_constants``).
        planned: The programs of ``model``'s set compiled before it, each
            ``(graph, flat inputs)`` (``plan_memory``).
        stored: The record of ``model``'s set (``Program.stored``), or
            ``None``.
        dump_tensors: Also write every tensor's values under
            ``output_dir/tensor_files``.
        check_sync: Run the race check when no tensor dump runs the program.

    Returns:
        The ``voyager`` IR ``Model`` written to ``model.txt``.
    """
    backend = config.backend()
    with timed("memory plan"):
        model.meta["memory_plan"] = plan_memory(
            model, config, flat_args, planned, stored
        )
    # The builders' graph, as planned, goes to a file of its own; the log
    # shows the graph the sync pass leaves, so the two read side by side.
    with open(os.path.join(output_dir, "bufferized_pre_sync.log"), "w") as f:
        f.write(print_bufferized_graph(model, to_string=True))
    # The sync pass: every dispatch a commit, every cross-unit dependency a
    # counter wait.
    with timed("synchronize"):
        synchronize(model, backend)
    print("Bufferized graph after synchronize:")
    print_bufferized_graph(model)

    # Without a dump the emitter reads only shapes and dtypes, so it runs on
    # fake inputs. The deferred constants are installed before it, so the
    # emitter reads them, and every node computed from them alone, as real
    # values, and the callers that run or save the graph find them in place.
    install_constants(model)
    # A dump runs the whole program under the race check as it records the
    # values; without one, the check runs the program on its own.
    if not dump_tensors and check_sync:
        with timed("sync check"):
            check_synchronization(model, flat_args)
    path = os.path.join(output_dir, "tensor_files")
    with timed("codegen"):
        params = gen_code_bufferized(
            model,
            flat_args if dump_tensors else list(map(fake_like, flat_args)),
            path if dump_tensors else None,
        )

    with open(os.path.join(output_dir, "model.txt"), "w") as f:
        f.write(text_format.MessageToString(params))
    with open(os.path.join(output_dir, "layers.txt"), "w") as f:
        f.write(print_layer_table(model, params, to_string=True))

    flush_tensor_files()
    return params
