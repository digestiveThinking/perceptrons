from perceptrons.domain.value_objects.training_step import TrainingStep


class NullRenderer:
    def on_step(self, step: TrainingStep) -> None:
        pass

    def on_epoch_end(self, epoch: int, loss: float) -> None:
        pass

    def on_training_complete(self) -> None:
        pass
