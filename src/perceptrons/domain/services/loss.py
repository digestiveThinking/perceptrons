def mse(predictions: list[float], targets: list[float]) -> float:
    """Mean Squared Error: average of (prediction - target)² across all outputs.

    This is the 'cost' the network is trying to minimise. The square serves
    two purposes: it makes all errors positive, and it penalises large errors
    disproportionately more than small ones — pushing the network harder when
    it is very wrong.
    """
    total = sum((p - t) ** 2 for p, t in zip(predictions, targets, strict=True))
    return total / len(predictions)

# TECH-DEBT: binary_cross_entropy needed before Kata 2 (classification tasks)
