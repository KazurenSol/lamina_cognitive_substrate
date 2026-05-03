import numpy as np
from .cell import Cell


class Field2D:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.cells = [[Cell() for _ in range(width)] for _ in range(height)]

    def inject_pattern(self, pattern: np.ndarray, strength: float = 1.0) -> None:
        h, w = pattern.shape
        for y in range(min(h, self.height)):
            for x in range(min(w, self.width)):
                if pattern[y, x] > 0:
                    self.cells[y][x].inject(strength)

    def tick(self) -> None:
        next_energy = np.zeros((self.height, self.width))

        for y in range(self.height):
            for x in range(self.width):
                c = self.cells[y][x]
                c.tick()

                share = c.energy * 0.05
                for nx, ny in self.neighbors(x, y):
                    next_energy[ny, nx] += share

        for y in range(self.height):
            for x in range(self.width):
                self.cells[y][x].energy += next_energy[y, x]
                self.cells[y][x].activation = min(
                    1.0,
                    self.cells[y][x].activation + next_energy[y, x],
                )

        # normalize field to prevent saturation
        total = 0.0
        for y in range(self.height):
            for x in range(self.width):
                total += self.cells[y][x].activation

        if total > 0:
            scale = (self.width * self.height) / total
            for y in range(self.height):
                for x in range(self.width):
                    self.cells[y][x].activation = min(
                        1.0,
                        self.cells[y][x].activation * scale
                    )

    def neighbors(self, x: int, y: int):
        candidates = [
            (x + 1, y),
            (x - 1, y),
            (x, y + 1),
            (x, y - 1),
        ]

        return [
            (nx, ny)
            for nx, ny in candidates
            if 0 <= nx < self.width and 0 <= ny < self.height
        ]

    def snapshot(self) -> np.ndarray:
        return np.array([
            [self.cells[y][x].activation for x in range(self.width)]
            for y in range(self.height)
        ])