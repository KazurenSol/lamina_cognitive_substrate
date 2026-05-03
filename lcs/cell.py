from dataclasses import dataclass


@dataclass
class Cell:
    activation: float = 0.0
    energy: float = 0.0
    phase: float = 0.0
    decay: float = 0.15

    def inject(self, amount: float) -> None:
        self.energy += amount
        self.activation = min(1.0, self.activation + amount)

    def tick(self) -> None:
        self.energy = max(0.0, self.energy - self.decay)
        self.activation = max(0.0, self.activation - self.decay)
        self.phase = (self.phase + self.energy) % 1.0