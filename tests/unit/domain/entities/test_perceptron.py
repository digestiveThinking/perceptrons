import pytest

from perceptrons.domain.entities.perceptron import Perceptron


def test_perceptron_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        Perceptron()  # type: ignore[abstract]
