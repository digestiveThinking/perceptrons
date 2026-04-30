from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class Weights:
    values: tuple[float, ...]

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> float:
        return self.values[index]

    def __iter__(self) -> Iterator[float]:
        return iter(self.values)
