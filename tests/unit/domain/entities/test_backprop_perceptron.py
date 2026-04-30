from perceptrons.domain.entities.backprop_perceptron import BackpropPerceptron
from perceptrons.domain.entities.perceptron import Perceptron
from perceptrons.domain.value_objects.activation import sigmoid
from perceptrons.domain.value_objects.weights import Weights


def test_backprop_perceptron_is_a_perceptron() -> None:
    assert isinstance(BackpropPerceptron(n_inputs=2), Perceptron)


def test_forward_with_sigmoid_returns_value_in_open_unit_interval() -> None:
    p = BackpropPerceptron(n_inputs=2, activation=sigmoid)
    output = p.forward(Weights((1.0, 1.0)))
    assert 0.0 < output < 1.0


def test_forward_is_deterministic() -> None:
    p = BackpropPerceptron(n_inputs=2)
    inputs = Weights((0.5, -0.3))
    assert p.forward(inputs) == p.forward(inputs)


def test_compute_delta_for_sigmoid() -> None:
    p = BackpropPerceptron(n_inputs=2, activation=sigmoid)
    output = 0.7
    target = 1.0
    delta = p.compute_delta(target=target, output=output)
    # δ = (target - output) * output * (1 - output)
    expected = (target - output) * output * (1.0 - output)
    assert abs(delta - expected) < 1e-9


def test_apply_delta_updates_weights_and_bias() -> None:
    p = BackpropPerceptron(n_inputs=2, activation=sigmoid)
    p._weights = Weights((0.0, 0.0))
    p._bias = 0.0
    before_w = p.weights
    p.apply_delta(delta=0.5, inputs=Weights((1.0, 1.0)), lr=0.1)
    assert p.weights != before_w
    assert p.bias != 0.0


def test_train_step_raises_not_implemented() -> None:
    import pytest
    p = BackpropPerceptron(n_inputs=2)
    with pytest.raises(NotImplementedError, match="layer context"):
        p.train_step(Weights((1.0, 0.0)), target=1.0)
