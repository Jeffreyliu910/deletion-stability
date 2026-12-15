"""Model factories, plus the logistic-regression algebra used for
self-influence scores and one-step Newton unlearning.

Logistic regression objective (matches scikit-learn's lbfgs solver, whose
intercept is not penalised):

    J(theta) = C * sum_i l_i(theta) + 0.5 * ||w||^2,   theta = (w, b)

with l_i the log-loss of example i. Because J is strictly convex, the fitted
model does not depend on the random seed; sanity_check.py verifies this.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

MODEL_NAMES = ("lr", "mlp", "gbm")
LR_C = 1.0


def make_model(name: str, seed: int):
    """Hyperparameters are fixed across all conditions (no per-deletion tuning)."""
    if name == "lr":
        return LogisticRegression(C=LR_C, max_iter=10_000, tol=1e-8, random_state=seed)
    if name == "mlp":
        return MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-4, early_stopping=True,
                             validation_fraction=0.1, n_iter_no_change=10, max_iter=300,
                             random_state=seed)
    if name == "gbm":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1,
                                              early_stopping=True, random_state=seed)
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


def fit(name: str, X: np.ndarray, y: np.ndarray, seed: int):
    return make_model(name, seed).fit(X, y)


def predict_proba(model, X: np.ndarray) -> np.ndarray:
    """P(y = 1 | x)."""
    return model.predict_proba(X)[:, 1]


# --------------------------------------------------------------------------- #
# Logistic-regression algebra
# --------------------------------------------------------------------------- #
def augment(X: np.ndarray) -> np.ndarray:
    """Append a constant column so theta = (w, b) acts on [x, 1]."""
    return np.hstack([X, np.ones((X.shape[0], 1))])


def lr_params(model: LogisticRegression) -> np.ndarray:
    return np.concatenate([model.coef_.ravel(), model.intercept_])


def lr_gradient(theta: np.ndarray, X: np.ndarray, y: np.ndarray, C: float = LR_C) -> np.ndarray:
    """Gradient of J at theta (should be ~0 at the fitted optimum)."""
    Xa = augment(X)
    p = expit(Xa @ theta)
    grad = C * Xa.T @ (p - y)
    grad[:-1] += theta[:-1]
    return grad


def lr_hessian(Xa: np.ndarray, p: np.ndarray, C: float = LR_C) -> np.ndarray:
    """Hessian of J: C * sum_i p_i (1 - p_i) x_i x_i^T + diag(1, ..., 1, 0)."""
    H = C * (Xa.T * (p * (1.0 - p))) @ Xa
    d = Xa.shape[1]
    H[np.arange(d - 1), np.arange(d - 1)] += 1.0
    return H


def lr_self_influence(model: LogisticRegression, X: np.ndarray, y: np.ndarray, C: float = LR_C) -> np.ndarray:
    """Self-influence g_i^T H^{-1} g_i with g_i = C (p_i - y_i) x_i (Koh & Liang, 2017).

    Large values mark training points whose removal moves the model the most.
    Needs no test data, so the deletion set is chosen without looking at T.
    """
    theta = lr_params(model)
    Xa = augment(X)
    p = expit(Xa @ theta)
    G = C * (p - y)[:, None] * Xa
    Hinv_Gt = np.linalg.solve(lr_hessian(Xa, p, C), G.T)
    return np.einsum("ij,ji->i", G, Hinv_Gt)


class LinearLogit:
    """Minimal logistic model with a scikit-learn style predict_proba."""

    def __init__(self, theta: np.ndarray):
        self.theta = theta

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = expit(X @ self.theta[:-1] + self.theta[-1])
        return np.column_stack([1.0 - p, p])


def newton_unlearn(model: LogisticRegression, X: np.ndarray, y: np.ndarray,
                   del_idx: np.ndarray, C: float = LR_C) -> LinearLogit:
    """One Newton step from the full-data optimum towards the optimum on D \\ D_del
    (approximate unlearning in the style of Guo et al., 2020, without noise).

    J_keep(theta) = J(theta) - C * sum_{i in D_del} l_i(theta), so at the full
    optimum grad J_keep = -C * sum_{del} grad l_i and
        theta_new = theta + H_keep^{-1} * C * sum_{del} (p_i - y_i) x_i.
    """
    theta = lr_params(model)
    Xa = augment(X)
    p = expit(Xa @ theta)
    keep = np.ones(len(y), dtype=bool)
    keep[del_idx] = False
    H_keep = lr_hessian(Xa[keep], p[keep], C)
    grad_del = C * Xa[del_idx].T @ (p[del_idx] - y[del_idx])
    return LinearLogit(theta + np.linalg.solve(H_keep, grad_del))
