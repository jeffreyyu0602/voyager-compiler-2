"""The state that a model gives its stages, as a sampler's latents or a cache:
they are compiled and checked from it (``driver.compile_model``), and what a
stage leaves in it is graded, also by what it changed."""

import torch

from voyager_compiler import (
    Program,
    Stage,
    add_compile_args,
    add_quantization_args,
    get_default_quantizer,
)
from voyager_compiler.codegen.bufferize import (
    FAR_OFF,
    grade_output,
    grade_state,
)
from voyager_compiler.driver import Family, accelerator_config, compile_model

BF16 = torch.bfloat16
SPEC = "int8,qs=microscaling,bs=16,ax=-1,pot=1"
ROWS, FEATURES = 32, 64


class Sampler(torch.nn.Module):
    """One step moves the latents, which the module holds."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(FEATURES, FEATURES)
        self.register_buffer("state", torch.randn(ROWS, FEATURES))

    def forward(self, time):
        moved = self.state + time * self.linear(self.state)
        return self.state.copy_(moved)


class OneStage(Family):
    """A family of one stage, ``step``, of a model."""

    stages = ("step",)

    def __init__(self, args, model, inputs):
        super().__init__(args, accelerator_config(args))
        self.model = model
        self.inputs = inputs

    def program(self, quantizer, names):
        stages = {name: Stage(self.model, self.inputs) for name in names}
        return Program(self.model, quantizer, stages, config=self.config)

    def calibration(self, names):
        return [[(name, self.inputs, {}) for name in names]] * 2


def compiled_and_checked(model, inputs, folder):
    """``driver.compile_model`` of a model under ``--debug``."""
    flags = (
        "--pe_array_size 16,16 --matrix_input_dtype int8 --no-draw_graph "
        "--scratchpad_size 262144 --scratchpad_banks 8"
    )
    args = add_compile_args(add_quantization_args()).parse_args(flags.split())
    vars(args).update(
        model="one_stage",
        stage=None,
        debug=True,
        model_output_dir=str(folder),
        conv2d_im2col=False,
        dump_tensors=False,
    )
    quantizer = get_default_quantizer(input_activation=SPEC, weight=SPEC)
    with torch.no_grad():
        return compile_model(OneStage(args, model, inputs), quantizer)


class Window(torch.nn.Module):
    """One step reads the state and makes it anew, here nearly as it was."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(FEATURES, FEATURES)
        self.register_buffer("state", torch.randn(ROWS, FEATURES))

    def forward(self, x):
        out = self.linear(self.state) + x
        return self.state.copy_(self.state * 1.0), out


class Memory(torch.nn.Module):
    """One step writes the state and does not return it."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(FEATURES, FEATURES)
        self.register_buffer("state", torch.randn(ROWS, FEATURES))

    def forward(self, x):
        out = self.linear(x)
        self.state[4:8] = out[4:8]
        return out + self.state


def built(kind):
    torch.manual_seed(0)
    return kind().to(BF16).eval()


def outputs(run):
    return torch.utils._pytree.tree_leaves(run["step"].outputs)


def far(got, want):
    return (got.float() - want.float()).norm() / want.float().norm()


def test_stages_start_from_the_state_the_model_gives(tmp_path):
    model, inputs = built(Sampler), (torch.tensor([0.5], dtype=BF16),)
    latents = model.state.clone()
    with torch.no_grad():
        expected = model(*inputs).clone()
        model.state.copy_(latents)
    compiled = compiled_and_checked(model, inputs, tmp_path)
    (reference,), (lowered,) = map(
        outputs, (compiled.reference, compiled.lowered)
    )
    assert far(reference, expected) < 0.05
    assert far(lowered, expected) < 0.05
    # Neither the calibration nor a run leaves its own latents behind.
    (state,) = compiled.program.state().values()
    assert torch.equal(state.reshape(latents.shape), latents)


def test_a_small_step_on_a_large_state_is_graded_itself(tmp_path):
    """The step is a hundredth of the latents: without it they are nearly
    right, but the step is all wrong."""
    model, inputs = built(Sampler), (torch.tensor([0.015625], dtype=BF16),)
    latents = model.state.clone()
    compiled = compiled_and_checked(model, inputs, tmp_path)
    grading = compiled.output_gradings["step"]
    reference = outputs(compiled.reference)
    assert far(latents, reference[0]) < 0.02
    assert grade_output(grading, 0, reference, outputs(compiled.lowered)).passed
    assert grade_output(grading, 0, reference, [latents]).score > 0.9


def test_a_state_that_is_made_anew_is_graded_whole(tmp_path):
    """What it held before may be the same, so its change tells nothing."""
    inputs = (torch.randn(ROWS, FEATURES, dtype=BF16),)
    compiled = compiled_and_checked(built(Window), inputs, tmp_path)
    grading = compiled.output_gradings["step"]
    reference = outputs(compiled.reference)
    rounded = [reference[0] * (1 + 2**-7), reference[1]]
    assert grade_output(grading, 0, reference, rounded).passed


def test_what_a_program_leaves_in_its_state_is_graded(tmp_path):
    """No output shows it. A part that is not written, and one that is written
    but should not be, are as far off as the values are large."""
    model, inputs = built(Memory), (torch.randn(ROWS, FEATURES, dtype=BF16),)
    start = model.state.clone()
    compiled = compiled_and_checked(model, inputs, tmp_path)
    grading = compiled.output_gradings["step"]
    (want,) = compiled.reference["step"].states.values()
    ((target, got),) = compiled.lowered["step"].states.items()
    assert grade_state(grading, target, want, got).passed
    beyond = got.clone()
    beyond[8:12] = got[4:8]
    for wrong in (start, beyond):
        assert grade_state(grading, target, want, wrong).score >= FAR_OFF
