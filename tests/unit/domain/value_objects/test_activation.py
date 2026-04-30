from perceptrons.domain.value_objects.activation import relu, sigmoid, step, tanh


def test_step_returns_zero_below_threshold() -> None:
    assert step(0.0) == 0


def test_step_returns_one_above_threshold() -> None:
    assert step(0.5) == 1


def test_step_returns_zero_at_exactly_zero() -> None:
    assert step(0.0) == 0


def test_sigmoid_at_zero_is_half() -> None:
    assert sigmoid(0.0) == 0.5


def test_sigmoid_large_positive_approaches_one() -> None:
    assert sigmoid(100.0) > 0.999


def test_sigmoid_large_negative_approaches_zero() -> None:
    assert sigmoid(-100.0) < 0.001


def test_tanh_at_zero_is_zero() -> None:
    assert tanh(0.0) == 0.0


def test_tanh_large_positive_approaches_one() -> None:
    assert tanh(100.0) > 0.999


def test_relu_negative_returns_zero() -> None:
    assert relu(-1.0) == 0.0


def test_relu_positive_returns_value() -> None:
    assert relu(2.0) == 2.0


def test_relu_zero_returns_zero() -> None:
    assert relu(0.0) == 0.0


def test_activations_are_callable_with_float() -> None:
    for fn in (step, sigmoid, tanh, relu):
        result = fn(0.5)
        assert isinstance(result, float)
