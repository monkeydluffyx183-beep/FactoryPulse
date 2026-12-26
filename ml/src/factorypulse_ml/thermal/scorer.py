def thermal_score(value: float, baseline: float, tolerance: float = 10.0) -> float:
    return max(0.0, min(1.0, abs(value - baseline) / max(tolerance, 1e-6)))
