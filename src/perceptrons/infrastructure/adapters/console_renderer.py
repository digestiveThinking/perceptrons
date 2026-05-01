from perceptrons.domain.value_objects.training_step import TrainingStep


class ConsoleRenderer:
    def on_step(self, step: TrainingStep) -> None:
        print(
            f"[{step.step:4d}] "
            f"pos=({step.position[0]:.4f}, {step.position[1]:.4f})  "
            f"f={step.f_value:.6f}  "
            f"grad=({step.gradient[0]:.4f}, {step.gradient[1]:.4f})  "
            f"lr={step.learning_rate}"
        )

    def on_epoch_end(self, epoch: int, loss: float) -> None:
        print(f"epoch={epoch}  loss={loss:.6f}")

    def on_training_complete(self) -> None:
        print("Training complete.")
