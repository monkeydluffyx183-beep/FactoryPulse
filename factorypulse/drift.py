"""Population and univariate drift checks for model monitoring."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence


def population_stability_index(reference: Sequence[float], current: Sequence[float], bins: int = 10) -> float:
    """Compute PSI using quantile-free fixed bins and smoothed frequencies."""
    if not reference or not current:
        return 0.0
    low, high = min(reference), max(reference)
    if high == low:
        high = low + 1.0
    width = (high - low) / bins
    ref_counts = [0] * bins
    cur_counts = [0] * bins
    for value in reference:
        index = min(bins - 1, max(0, int((value - low) / width)))
        ref_counts[index] += 1
    for value in current:
        index = min(bins - 1, max(0, int((value - low) / width)))
        cur_counts[index] += 1
    psi = 0.0
    for r, c in zip(ref_counts, cur_counts, strict=True):
        # smoothing avoids infinite values for unseen bins
        r_prob = max((r + 0.5) / (len(reference) + 0.5 * bins), 1e-9)
        c_prob = max((c + 0.5) / (len(current) + 0.5 * bins), 1e-9)
        psi += (c_prob - r_prob) * math.log(c_prob / r_prob)
    return psi


def ks_statistic(reference: Sequence[float], current: Sequence[float]) -> float:
    """Two-sample Kolmogorov–Smirnov statistic without SciPy."""
    if not reference or not current:
        return 0.0
    values = sorted(set(reference + current))
    max_difference = 0.0
    for value in values:
        ref_cdf = sum(x <= value for x in reference) / len(reference)
        cur_cdf = sum(x <= value for x in current) / len(current)
        max_difference = max(max_difference, abs(ref_cdf - cur_cdf))
    return max_difference


def detect_drift(reference: Sequence[float], current: Sequence[float], threshold: float = 0.25) -> dict:
    psi = population_stability_index(reference, current)
    ks = ks_statistic(reference, current)
    return {
        "psi": psi,
        "ks_statistic": ks,
        "threshold": threshold,
        "is_drift": psi >= threshold or ks >= 0.2,
        "reference_count": len(reference),
        "current_count": len(current),
        "reference_mean": statistics.fmean(reference) if reference else 0.0,
        "current_mean": statistics.fmean(current) if current else 0.0,
    }
