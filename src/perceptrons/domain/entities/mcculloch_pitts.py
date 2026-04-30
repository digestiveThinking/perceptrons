from perceptrons.domain.entities.perceptron import Perceptron
from perceptrons.domain.value_objects.weights import Weights


class McCullochPittsNeuron(Perceptron):
    """The original 1943 neuron by McCulloch and Pitts.

    A purely logical unit: fires (output=1) if the weighted sum of its inputs
    exceeds a fixed threshold; stays silent (output=0) otherwise. Weights are
    set manually by the programmer — there is no learning rule. This neuron
    can implement any boolean logic gate.
    """

    def __init__(self, n_inputs: int, threshold: float) -> None:
        self._weights = Weights(tuple(0.0 for _ in range(n_inputs)))
        self._threshold = threshold

    def set_weights(self, weights: Weights) -> None:
        self._weights = weights

    def forward(self, inputs: Weights) -> float:
        weighted_sum = sum(w * x for w, x in zip(self._weights, inputs, strict=True))
        return 1.0 if weighted_sum > self._threshold else 0.0

    def train_step(self, inputs: Weights, target: float) -> None:
        raise NotImplementedError(
            "McCulloch-Pitts neurons do not learn. Set weights manually."
        )

    @property
    def weights(self) -> Weights:
        return self._weights

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def bias(self) -> float:
        return 0.0
