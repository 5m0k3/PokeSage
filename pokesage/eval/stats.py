"""Statistics for the eval report (roadmap 1, 6.3): agreement, confidence intervals, paired tests."""

from __future__ import annotations

from collections import Counter


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """Agreement between two graders beyond chance: 1 perfect, 0 chance (roadmap 6.2 needs >= 0.7)."""
    n = len(a)
    if n == 0 or n != len(b):
        raise ValueError("two equal, non-empty label lists")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def bootstrap_ci(xs: list, n: int = 10000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """95% bootstrap interval of the mean: re-sample the questions with replacement n times."""
    import numpy as np
    a = np.asarray(xs, dtype=float)
    if len(a) == 0:
        return (float("nan"), float("nan"))
    means = a[np.random.default_rng(seed).integers(0, len(a), (n, len(a)))].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def mcnemar(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """Paired test of two systems on the same questions, from the disagreements only.
    Returns (fixed: b right where a was wrong, broken: a right where b is wrong, exact two-sided p)."""
    from math import comb
    fixed = sum(1 for x, y in zip(a, b) if not x and y)
    broken = sum(1 for x, y in zip(a, b) if x and not y)
    m = fixed + broken
    if m == 0:
        return fixed, broken, 1.0
    p = 2 * sum(comb(m, k) for k in range(min(fixed, broken) + 1)) / 2 ** m
    return fixed, broken, min(1.0, p)
