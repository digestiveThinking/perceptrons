from perceptrons.domain.entities.layer import Layer
from perceptrons.domain.value_objects.activation import sigmoid
from perceptrons.domain.value_objects.weights import Weights


def test_layer_creates_correct_number_of_neurons() -> None:
    layer = Layer(n=3, n_inputs=2, activation=sigmoid)
    assert len(layer) == 3


def test_layer_forward_returns_weights_with_one_output_per_neuron() -> None:
    layer = Layer(n=3, n_inputs=2, activation=sigmoid)
    output = layer.forward(Weights((1.0, 0.5)))
    assert isinstance(output, Weights)
    assert len(output) == 3


def test_layer_forward_values_are_in_sigmoid_range() -> None:
    layer = Layer(n=4, n_inputs=2, activation=sigmoid)
    output = layer.forward(Weights((1.0, -1.0)))
    for value in output:
        assert 0.0 < value < 1.0


def test_layer_exposes_neurons_as_readable_sequence() -> None:
    layer = Layer(n=2, n_inputs=3, activation=sigmoid)
    assert len(layer.neurons) == 2


def test_layer_neurons_cannot_be_replaced() -> None:
    import pytest
    layer = Layer(n=2, n_inputs=2, activation=sigmoid)
    with pytest.raises(AttributeError):
        layer.neurons = []  # type: ignore[misc]
