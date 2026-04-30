import pytest

from perceptrons.domain.value_objects.training_step import TrainingStep


def test_training_step_stores_all_five_values() -> None:
    ts = TrainingStep(
        step=0,
        position=(3.0, -2.0),
        f_value=13.0,
        gradient=(6.0, -4.0),
        learning_rate=0.1,
    )
    assert ts.step == 0
    assert ts.position == (3.0, -2.0)
    assert ts.f_value == 13.0
    assert ts.gradient == (6.0, -4.0)
    assert ts.learning_rate == 0.1


def _make_step(n: int = 1) -> TrainingStep:
    return TrainingStep(
        step=n,
        position=(1.0, 2.0),
        f_value=5.0,
        gradient=(2.0, 4.0),
        learning_rate=0.01,
    )


def test_training_step_equality_by_value() -> None:
    assert _make_step() == _make_step()


def test_training_step_is_immutable() -> None:
    ts = _make_step()
    with pytest.raises((AttributeError, TypeError)):
        ts.step = 99  # type: ignore[misc]


def test_training_step_repr_contains_step_number() -> None:
    ts = TrainingStep(
        step=42,
        position=(0.0, 0.0),
        f_value=0.0,
        gradient=(0.0, 0.0),
        learning_rate=0.1,
    )
    assert "42" in repr(ts)
