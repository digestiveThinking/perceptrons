import random

from perceptrons.domain.entities.perceptron import Perceptron
from perceptrons.domain.value_objects.activation import ActivationFunction, sigmoid
from perceptrons.domain.value_objects.weights import Weights


class BackpropPerceptron(Perceptron):
    """A neuron that participates in backpropagation training.

    Unlike Rosenblatt's perceptron, this neuron cannot train itself in
    isolation — it needs to know the error signal coming from the layer
    ahead of it. That signal is the 'delta' (δ), computed by the layer
    and passed down via apply_delta().

    The two public methods that make backprop visible:
      - compute_delta(target, output): how much this neuron contributed to
        the error, scaled by the derivative of its activation function.
      - apply_delta(delta, inputs, lr): update weights given that signal.

    These are intentionally public — they are the lesson, not an implementation
    detail to hide.
    """

    def __init__(
        self,
        n_inputs: int,
        activation: ActivationFunction = sigmoid,
    ) -> None:
        self._weights = Weights(
            tuple(random.uniform(-0.5, 0.5) for _ in range(n_inputs))
        )
        self._bias: float = random.uniform(-0.5, 0.5)
        self._activation = activation

    def forward(self, inputs: Weights) -> float:
        weighted_sum = sum(w * x for w, x in zip(self._weights, inputs, strict=True))
        return self._activation(weighted_sum + self._bias)

    def compute_delta(self, target: float, output: float) -> float:
        """Compute δ = (target - output) * σ'(output).

        For sigmoid: σ'(output) = output * (1 - output).
        This is the error signal this neuron sends backward.
        """
        return (target - output) * output * (1.0 - output)

    def apply_delta(self, delta: float, inputs: Weights, lr: float) -> None:
        """Adjust weights and bias by the backpropagated error signal.

        w_i += lr * δ * x_i
        b   += lr * δ
        """
        updated = tuple(
            w + lr * delta * x
            for w, x in zip(self._weights, inputs, strict=True)
        )
        self._weights = Weights(updated)
        self._bias += lr * delta

    def train_step(self, inputs: Weights, target: float) -> None:
        raise NotImplementedError(
            "Use TrainNetwork use case for backprop training — "
            "single-step backprop requires layer context."
        )

    @property
    def weights(self) -> Weights:
        return self._weights

    @property
    def bias(self) -> float:
        return self._bias
