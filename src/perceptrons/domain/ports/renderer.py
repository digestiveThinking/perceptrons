from typing import Protocol, runtime_checkable

from perceptrons.domain.value_objects.training_step import TrainingStep


@runtime_checkable
class IRenderer(Protocol):
    def on_step(self, step: TrainingStep) -> None: ...
    def on_epoch_end(self, epoch: int, loss: float) -> None: ...
    def on_training_complete(self) -> None: ...
