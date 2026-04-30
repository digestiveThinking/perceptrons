import random

from perceptrons.domain.entities.perceptron import Perceptron
from perceptrons.domain.value_objects.activation import ActivationFunction, step
from perceptrons.domain.value_objects.weights import Weights


class RosenblattPerceptron(Perceptron):
    """Rosenblatt's 1957 perceptron with the delta learning rule.

    Unlike McCulloch-Pitts, this neuron adjusts its own weights and bias
    from labeled examples. The delta rule is:

        error  = target - output
        w_i   += lr * error * x_i
        bias  += lr * error

    If the prediction is correct (error=0), nothing changes.
    If wrong, weights shift in the direction that would have produced
    the right answer. This guarantees convergence on linearly separable data.
    """

    def __init__(
        self,
        n_inputs: int,
        lr: float,
        activation: ActivationFunction = step,
    ) -> None:
        # Small random initialisation breaks symmetry between neurons
        # when multiple perceptrons are stacked later.
        self._weights = Weights(
            tuple(random.uniform(-0.5, 0.5) for _ in range(n_inputs))
        )
        self._bias: float = 0.0
        self._lr = lr
        self._activation = activation

    def forward(self, inputs: Weights) -> float:
        weighted_sum = sum(w * x for w, x in zip(self._weights, inputs, strict=True))
        return self._activation(weighted_sum + self._bias)

    def train_step(self, inputs: Weights, target: float) -> None:
        output = self.forward(inputs)
        error = target - output
        # TPP: variable → assignment (mutating weights via new Weights VO)
        updated = tuple(
            w + self._lr * error * x
            for w, x in zip(self._weights, inputs, strict=True)
        )
        self._weights = Weights(updated)
        self._bias += self._lr * error

    @property
    def weights(self) -> Weights:
        return self._weights

    @property
    def bias(self) -> float:
        return self._bias
