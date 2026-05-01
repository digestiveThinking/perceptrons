from perceptrons.domain.entities.werbos_perceptron import WerbosPerceptron
from perceptrons.domain.value_objects.activation import ActivationFunction, sigmoid
from perceptrons.domain.value_objects.weights import Weights


class Layer:
    """An ordered collection of WerbosPerceptrons sharing the same activation.

    The Layer is the unit of composition in a network. It takes a Weights
    vector (outputs of the previous layer) and returns a new Weights vector
    (one float per neuron). No numpy — just a Python list comprehension over
    each neuron's forward() call. This makes the fan-out structure explicit.
    """

    def __init__(
        self,
        n: int,
        n_inputs: int,
        activation: ActivationFunction = sigmoid,
    ) -> None:
        self._neurons = [WerbosPerceptron(n_inputs, activation) for _ in range(n)]

    def forward(self, inputs: Weights) -> Weights:
        return Weights(tuple(neuron.forward(inputs) for neuron in self._neurons))

    def __len__(self) -> int:
        return len(self._neurons)

    @property
    def neurons(self) -> list[WerbosPerceptron]:
        return self._neurons
