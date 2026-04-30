from perceptrons.domain.services.loss import mse


def test_mse_perfect_prediction_is_zero() -> None:
    assert mse([1.0], [1.0]) == 0.0


def test_mse_single_unit_error() -> None:
    assert mse([0.0], [1.0]) == 1.0


def test_mse_averages_over_multiple_outputs() -> None:
    assert mse([0.5, 0.5], [1.0, 0.0]) == 0.25


def test_mse_is_always_non_negative() -> None:
    assert mse([0.0], [1.0]) >= 0.0
    assert mse([1.0], [0.0]) >= 0.0
