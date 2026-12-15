"""Aggregate and individual-level comparison of an original model f0 and a
model f1 retrained after deletion, both evaluated on the same fixed test set.

Notation: p0, p1 are predicted probabilities of the favourable outcome;
yhat = 1[p >= threshold].
"""
from __future__ import annotations

import numpy as np


def _rate(mask: np.ndarray) -> float:
    return float(mask.mean()) if mask.size else float("nan")


def dp_gap(yhat: np.ndarray, g: np.ndarray) -> float:
    """Demographic-parity gap: P(yhat=1 | g=1) - P(yhat=1 | g=0)."""
    return _rate(yhat[g == 1]) - _rate(yhat[g == 0])


def eo_gap(yhat: np.ndarray, y: np.ndarray, g: np.ndarray) -> float:
    """Equal-opportunity gap: TPR(g=1) - TPR(g=0)."""
    return _rate(yhat[(g == 1) & (y == 1)]) - _rate(yhat[(g == 0) & (y == 1)])


def compare(y: np.ndarray, g: np.ndarray, p0: np.ndarray, p1: np.ndarray,
            threshold: float = 0.5) -> dict[str, float]:
    """All per-run metrics. Rates are fractions of the (sub)population, not percentages.

    flip_rate            share of test points whose predicted label changed
    harmful_flip_rate    share that went favourable -> unfavourable (yhat0=1, yhat1=0)
    beneficial_flip_rate share that went unfavourable -> favourable
    *_abs_dp             summaries of |p1 - p0| (tails matter for individuals)
    *_g0 / *_g1          the same, restricted to each group
    dp_gap*, eo_gap*     group-fairness gaps before (0) and after (1) deletion
    """
    yh0, yh1 = p0 >= threshold, p1 >= threshold
    flip = yh0 != yh1
    harmful = yh0 & ~yh1
    beneficial = ~yh0 & yh1
    adp = np.abs(p1 - p0)
    acc0, acc1 = _rate(yh0 == y), _rate(yh1 == y)

    out = {
        "acc0": acc0,
        "acc1": acc1,
        "delta_acc": acc1 - acc0,
        "flip_rate": _rate(flip),
        "harmful_flip_rate": _rate(harmful),
        "beneficial_flip_rate": _rate(beneficial),
        "mean_abs_dp": float(adp.mean()),
        "p95_abs_dp": float(np.quantile(adp, 0.95)),
        "p99_abs_dp": float(np.quantile(adp, 0.99)),
        "max_abs_dp": float(adp.max()),
    }
    for k in (0, 1):
        m = g == k
        out[f"flip_rate_g{k}"] = _rate(flip[m])
        out[f"harmful_flip_rate_g{k}"] = _rate(harmful[m])
        out[f"mean_abs_dp_g{k}"] = float(adp[m].mean())
        out[f"acc1_g{k}"] = _rate(yh1[m] == y[m])
    out["dp_gap0"], out["dp_gap1"] = dp_gap(yh0, g), dp_gap(yh1, g)
    out["eo_gap0"], out["eo_gap1"] = eo_gap(yh0, y, g), eo_gap(yh1, y, g)
    out["delta_dp_gap"] = out["dp_gap1"] - out["dp_gap0"]
    out["delta_eo_gap"] = out["eo_gap1"] - out["eo_gap0"]
    return out


def flip_frequency(p0: np.ndarray, P1: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Per-individual instability pi_i: share of retrained models (rows of P1)
    whose label for test point i differs from f0's label."""
    return ((P1 >= threshold) != (p0 >= threshold)[None, :]).mean(axis=0)
