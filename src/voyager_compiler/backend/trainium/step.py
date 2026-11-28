"""What follows ``compile()`` for a Trainium step: its prediction, its NKI
translation and the references a translation is checked against."""

import json
import os

from .translate import immediates, record, translate, write_predicted


def write_step(gm, model, out_dir, args, steps, *, config):
    """Translate the compiled step ``gm`` into NKI in ``out_dir`` and save
    what checks it.

    Writes, in this order so that a step the translator rejects still has
    them: ``immediates.json`` (the value of every immediate box, which a
    later translation reads without compiling) and ``predicted.json``
    (``write_predicted``); then the translation and ``tensors.pt``
    (``record``).  Prints the kernel calls and the predicted time.

    It is Trainium's ``Backend.after_compile``, bound to its config.

    Args:
        gm: The bufferized graph ``compile`` left.
        model: The ``voyager`` IR ``Model`` it wrote.
        out_dir: The directory ``compile`` wrote into.
        args: The flat inputs ``gm`` runs on.
        steps: Record every step's result, not only the inputs and
            parameters (``record``).
        config: The ``TrainiumConfig`` it compiled for.
    """
    values = immediates(gm, model)
    with open(os.path.join(out_dir, "immediates.json"), "w") as f:
        json.dump(values, f)
    total_ms = write_predicted(out_dir)
    manifest = translate(model, out_dir, config, values)
    kernels = [s for s in manifest["steps"] if s["kernel"] is not None]
    record(gm, args, manifest, os.path.join(out_dir, "tensors.pt"), steps)
    print(
        f"{len(kernels)} kernel calls, predicted "
        f"{total_ms:.3f} ms -> {out_dir}"
    )
