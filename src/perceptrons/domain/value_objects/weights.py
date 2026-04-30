from dataclasses import dataclass


@dataclass(frozen=True)
class Weights:
    values: tuple[float, ...]

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> float:
        return self.values[index]
