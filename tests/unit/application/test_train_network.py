import random

from perceptrons.application.use_cases.train_network import train_network
from perceptrons.domain.entities.layer import Layer
from perceptrons.domain.value_objects.training_step import TrainingStep
from perceptrons.domain.value_objects.weights import Weights


class SpyRenderer:
    def __init__(self) -> None:
        self.epoch_calls: list[tuple[int, float]] = []
        self.complete_count = 0

    def on_step(self, step: TrainingStep) -> None:
        pass

    def on_epoch_end(self, epoch: int, loss: float) -> None:
        self.epoch_calls.append((epoch, loss))

    def on_training_complete(self) -> None:
        self.complete_count += 1


XOR_X = [
    Weights((0.0, 0.0)),
    Weights((0.0, 1.0)),
    Weights((1.0, 0.0)),
    Weights((1.0, 1.0)),
]
XOR_Y = [[0.0], [1.0], [1.0], [0.0]]


def _xor_layers(seed: int) -> list[Layer]:
    random.seed(seed)
    return [Layer(n=2, n_inputs=2), Layer(n=1, n_inputs=2)]


def test_on_epoch_end_called_once_per_epoch() -> None:
    layers = _xor_layers(0)
    renderer = SpyRenderer()
    train_network(layers, XOR_X, XOR_Y, lr=0.5, epochs=10, renderer=renderer)
    assert len(renderer.epoch_calls) == 10


def test_on_training_complete_called_exactly_once() -> None:
    layers = _xor_layers(0)
    renderer = SpyRenderer()
    train_network(layers, XOR_X, XOR_Y, lr=0.5, epochs=10, renderer=renderer)
    assert renderer.complete_count == 1


def test_epoch_index_passed_to_renderer_is_sequential() -> None:
    layers = _xor_layers(0)
    renderer = SpyRenderer()
    train_network(layers, XOR_X, XOR_Y, lr=0.5, epochs=5, renderer=renderer)
    assert [ep for ep, _ in renderer.epoch_calls] == list(range(5))


def test_xor_loss_decreases_over_training() -> None:
    layers = _xor_layers(42)
    renderer = SpyRenderer()
    train_network(layers, XOR_X, XOR_Y, lr=0.5, epochs=1000, renderer=renderer)
    losses = [loss for _, loss in renderer.epoch_calls]
    assert losses[-1] < losses[0]
