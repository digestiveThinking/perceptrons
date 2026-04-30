import math
from typing import Protocol, runtime_checkable


@runtime_checkable
class ActivationFunction(Protocol):
    def __call__(self, x: float) -> float: ...


def step(x: float) -> float:
    return 1.0 if x > 0.0 else 0.0


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def tanh(x: float) -> float:
    return math.tanh(x)


def relu(x: float) -> float:
    return max(0.0, x)
