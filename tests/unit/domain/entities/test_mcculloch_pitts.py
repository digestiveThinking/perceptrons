import pytest

from perceptrons.domain.entities.mcculloch_pitts import McCullochPittsNeuron
from perceptrons.domain.entities.perceptron import Perceptron
from perceptrons.domain.value_objects.weights import Weights


def test_mcculloch_pitts_is_a_perceptron() -> None:
    n = McCullochPittsNeuron(n_inputs=2, threshold=0.5)
    assert isinstance(n, Perceptron)


def test_fires_when_weighted_sum_exceeds_threshold() -> None:
    n = McCullochPittsNeuron(n_inputs=2, threshold=0.7)
    n.set_weights(Weights((0.5, 0.5)))
    assert n.forward(Weights((1.0, 1.0))) == 1.0


def test_silent_when_weighted_sum_below_threshold() -> None:
    n = McCullochPittsNeuron(n_inputs=2, threshold=0.7)
    n.set_weights(Weights((0.5, 0.5)))
    assert n.forward(Weights((1.0, 0.0))) == 0.0


def test_and_gate() -> None:
    n = McCullochPittsNeuron(n_inputs=2, threshold=0.7)
    n.set_weights(Weights((0.5, 0.5)))
    assert n.forward(Weights((1.0, 1.0))) == 1.0
    assert n.forward(Weights((1.0, 0.0))) == 0.0
    assert n.forward(Weights((0.0, 1.0))) == 0.0
    assert n.forward(Weights((0.0, 0.0))) == 0.0


def test_or_gate() -> None:
    n = McCullochPittsNeuron(n_inputs=2, threshold=0.4)
    n.set_weights(Weights((0.5, 0.5)))
    assert n.forward(Weights((1.0, 1.0))) == 1.0
    assert n.forward(Weights((1.0, 0.0))) == 1.0
    assert n.forward(Weights((0.0, 1.0))) == 1.0
    assert n.forward(Weights((0.0, 0.0))) == 0.0


def test_weights_and_threshold_are_readable() -> None:
    n = McCullochPittsNeuron(n_inputs=2, threshold=0.5)
    n.set_weights(Weights((0.6, 0.4)))
    assert n.weights == Weights((0.6, 0.4))
    assert n.threshold == 0.5
    assert n.bias == 0.0


def test_train_step_raises_not_implemented() -> None:
    n = McCullochPittsNeuron(n_inputs=2, threshold=0.5)
    with pytest.raises(NotImplementedError, match="do not learn"):
        n.train_step(Weights((1.0, 0.0)), target=1.0)
