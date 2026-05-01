import io
import sys

from perceptrons.domain.value_objects.training_step import TrainingStep
from perceptrons.infrastructure.adapters.console_renderer import ConsoleRenderer


def _capture(fn: object) -> str:
    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    assert callable(fn)
    fn()
    sys.stdout = old
    return buf.getvalue()


STEP = TrainingStep(
    step=1,
    position=(3.0, 2.0),
    f_value=13.0,
    gradient=(6.0, 4.0),
    learning_rate=0.1,
)


def test_on_step_prints_step_number() -> None:
    renderer = ConsoleRenderer()
    output = _capture(lambda: renderer.on_step(STEP))
    assert "1" in output


def test_on_step_prints_position() -> None:
    renderer = ConsoleRenderer()
    output = _capture(lambda: renderer.on_step(STEP))
    assert "3.0000" in output
    assert "2.0000" in output


def test_on_step_prints_f_value() -> None:
    renderer = ConsoleRenderer()
    output = _capture(lambda: renderer.on_step(STEP))
    assert "13.000000" in output


def test_on_epoch_end_prints_epoch_and_loss() -> None:
    renderer = ConsoleRenderer()
    output = _capture(lambda: renderer.on_epoch_end(5, 0.042))
    assert "5" in output
    assert "0.042" in output


def test_on_training_complete_prints_something() -> None:
    renderer = ConsoleRenderer()
    output = _capture(lambda: renderer.on_training_complete())
    assert len(output) > 0
