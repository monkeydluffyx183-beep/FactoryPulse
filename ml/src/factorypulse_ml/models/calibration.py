"""Simple score calibration helpers."""

import math


class Calibrator:
    def __init__(self, scale: float = 1.0, bias: float = 0.0):
        self.scale, self.bias = scale, bias

    def predict(self, score: float) -> float:
        value = 1 / (1 + math.exp(-max(-700, min(700, self.scale * score + self.bias))))
        return max(0.0, min(1.0, value))
