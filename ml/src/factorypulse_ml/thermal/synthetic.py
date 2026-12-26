import math
import random


def synthetic_temperature(periods: int = 50, seed: int = 42) -> list[float]:
    rng = random.Random(seed)
    return [180 + 20 * math.sin(i / 5) + rng.gauss(0, 1) for i in range(periods)]
