from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingStep:
    step: int
    position: tuple[float, float]
    f_value: float
    gradient: tuple[float, float]
    learning_rate: float
