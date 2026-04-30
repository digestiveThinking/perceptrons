from perceptrons.domain.value_objects.weights import Weights


def test_weights_stores_values() -> None:
    w = Weights((0.5, -0.3))
    assert w[0] == 0.5
    assert w[1] == -0.3


def test_weights_length() -> None:
    w = Weights((0.5, -0.3, 0.1))
    assert len(w) == 3


def test_weights_equality() -> None:
    assert Weights((0.5,)) == Weights((0.5,))
    assert Weights((0.5,)) != Weights((0.9,))


def test_weights_is_immutable() -> None:
    w = Weights((0.5, -0.3))
    try:
        w.values = (1.0, 2.0)  # type: ignore[misc]
        raise AssertionError("should have raised")
    except (AttributeError, TypeError):
        pass


def test_weights_repr_is_readable() -> None:
    w = Weights((0.5, -0.3))
    assert "0.5" in repr(w)
    assert "-0.3" in repr(w)
