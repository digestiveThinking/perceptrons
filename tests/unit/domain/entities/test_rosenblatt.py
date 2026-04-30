from perceptrons.domain.entities.perceptron import Perceptron
from perceptrons.domain.entities.rosenblatt import RosenblattPerceptron
from perceptrons.domain.value_objects.weights import Weights


def test_rosenblatt_is_a_perceptron() -> None:
    p = RosenblattPerceptron(n_inputs=2, lr=0.1)
    assert isinstance(p, Perceptron)


def test_correct_prediction_does_not_change_weights() -> None:
    p = RosenblattPerceptron(n_inputs=2, lr=0.1)
    p._weights = Weights((0.5, 0.5))
    p._bias = 0.0
    before = p.weights
    p.train_step(Weights((1.0, 1.0)), target=1.0)  # sum=1.0 → fires → correct
    assert p.weights == before


def test_wrong_prediction_updates_weights_toward_target() -> None:
    p = RosenblattPerceptron(n_inputs=2, lr=0.5)
    p._weights = Weights((0.0, 0.0))
    p._bias = 0.0
    # output=0, target=1 → error=1 → weights increase
    p.train_step(Weights((1.0, 1.0)), target=1.0)
    assert p.weights[0] > 0.0
    assert p.weights[1] > 0.0
    assert p.bias > 0.0


def test_weights_and_bias_readable_after_step() -> None:
    p = RosenblattPerceptron(n_inputs=2, lr=0.1)
    _ = p.weights
    _ = p.bias


def test_converges_on_and_gate() -> None:
    p = RosenblattPerceptron(n_inputs=2, lr=0.1)
    data = [
        (Weights((1.0, 1.0)), 1.0),
        (Weights((1.0, 0.0)), 0.0),
        (Weights((0.0, 1.0)), 0.0),
        (Weights((0.0, 0.0)), 0.0),
    ]
    for _ in range(50):
        for inputs, target in data:
            p.train_step(inputs, target)

    for inputs, target in data:
        assert p.forward(inputs) == target, f"AND gate failed for {inputs}"
