from perceptrons.domain.ports.renderer import IRenderer
from perceptrons.domain.value_objects.training_step import TrainingStep
from perceptrons.infrastructure.adapters.null_renderer import NullRenderer


def _make_step() -> TrainingStep:
    return TrainingStep(
        step=0,
        position=(1.0, 1.0),
        f_value=2.0,
        gradient=(2.0, 2.0),
        learning_rate=0.1,
    )


def test_null_renderer_satisfies_irenderer_protocol() -> None:
    assert isinstance(NullRenderer(), IRenderer)


def test_null_renderer_on_step_does_not_raise() -> None:
    NullRenderer().on_step(_make_step())


def test_null_renderer_on_epoch_end_does_not_raise() -> None:
    NullRenderer().on_epoch_end(epoch=1, loss=0.5)


def test_null_renderer_on_training_complete_does_not_raise() -> None:
    NullRenderer().on_training_complete()


def test_null_renderer_has_no_external_imports() -> None:
    import ast
    import inspect

    import perceptrons.infrastructure.adapters.null_renderer as mod

    source = inspect.getsource(mod)
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in getattr(node, "names", []):
                assert not alias.name.startswith(("numpy", "textual", "rich")), (
                    f"NullRenderer must not import {alias.name}"
                )
