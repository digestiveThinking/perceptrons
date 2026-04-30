from abc import ABC, abstractmethod

from perceptrons.domain.value_objects.weights import Weights


class Perceptron(ABC):
    """Base class for all neuron types in the historical progression.

    Uses ABC (not Protocol) because McCullochPittsNeuron, RosenblattPerceptron
    and BackpropPerceptron ARE perceptrons — an identity relationship, not a
    structural one. ABC enforces the contract at class-definition time:
    forgetting to implement forward() raises TypeError immediately, not later
    at the call site.
    """

    @abstractmethod
    def forward(self, inputs: Weights) -> float:
        """Compute the neuron's output for a given set of inputs.

        This is the 'activation' step: take weighted inputs, apply some
        function, return a number. What that function is depends on the
        neuron type (threshold, sigmoid, etc.) — hence abstract.
        """
        ...

    @abstractmethod
    def train_step(self, inputs: Weights, target: float) -> None:
        """Adjust internal state (weights, bias) given one training example.

        Not all neuron types can learn — McCulloch-Pitts raises NotImplementedError.
        For those that do, each subclass applies its own learning rule
        (delta rule, gradient descent, etc.).
        """
        ...

    @property
    @abstractmethod
    def weights(self) -> Weights:
        """The current connection strengths from each input to this neuron.

        Exposed as a readable property so a student can inspect and print
        them at any point — zero magic, full transparency.
        """
        ...

    @property
    @abstractmethod
    def bias(self) -> float:
        """A learnable offset that shifts the activation threshold.

        Biologically: the neuron's resting excitability.
        Mathematically: the intercept in the linear combination w·x + b.
        Without bias, the decision boundary is forced through the origin.
        """
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(weights={self.weights}, bias={self.bias})"
