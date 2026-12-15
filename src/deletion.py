"""Deletion strategies: which training points D_del are removed.

Every strategy removes exactly round(rho * n) points from the training set of
n points, so strategies are compared at equal deletion budget. Deletion sets
are chosen from a *reference* logistic regression and k-means fitted on the
full training set, and the same sets are reused for every evaluated model,
which keeps cross-model comparisons clean.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.special import expit
from sklearn.cluster import KMeans

from .train import LR_C, augment, lr_params, lr_self_influence


class InfeasibleDeletion(ValueError):
    """The requested budget exceeds the pool the strategy may delete from."""


@dataclass
class DeletionContext:
    X: np.ndarray
    y: np.ndarray
    g: np.ndarray
    losses: np.ndarray          # per-example log-loss under the reference LR
    self_influence: np.ndarray  # per-example self-influence under the reference LR
    centers: np.ndarray         # k-means centroids of X


def build_context(X: np.ndarray, y: np.ndarray, g: np.ndarray, ref_lr, n_clusters: int = 20,
                  seed: int = 0, C: float = LR_C) -> DeletionContext:
    p = np.clip(expit(augment(X) @ lr_params(ref_lr)), 1e-12, 1 - 1e-12)
    losses = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    infl = lr_self_influence(ref_lr, X, y, C)
    centers = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit(X).cluster_centers_
    return DeletionContext(X, y, g, losses, infl, centers)


def n_delete(n: int, rho: float) -> int:
    return int(round(rho * n))


def _sample(pool: np.ndarray, k: int, rng: np.random.Generator, what: str) -> np.ndarray:
    if k > len(pool):
        raise InfeasibleDeletion(f"{what}: need {k} points but the pool has only {len(pool)}")
    return rng.choice(pool, size=k, replace=False)


# --------------------------------------------------------------------------- #
# Strategies. Signature: (ctx, rho, rng) -> indices into the training set.
# --------------------------------------------------------------------------- #
def select_random(ctx: DeletionContext, rho: float, rng: np.random.Generator) -> np.ndarray:
    """Uniform deletion: the null baseline for 'any deletion of this size'."""
    return _sample(np.arange(len(ctx.y)), n_delete(len(ctx.y), rho), rng, "random")


def select_group(ctx: DeletionContext, rho: float, rng: np.random.Generator) -> np.ndarray:
    """All deletion requests come from the protected group (g = 1)."""
    return _sample(np.flatnonzero(ctx.g == 1), n_delete(len(ctx.y), rho), rng, "group")


def select_group_label(ctx: DeletionContext, rho: float, rng: np.random.Generator) -> np.ndarray:
    """Requests come from protected-group members with a favourable label (g = 1, y = 1)."""
    pool = np.flatnonzero((ctx.g == 1) & (ctx.y == 1))
    return _sample(pool, n_delete(len(ctx.y), rho), rng, "group_label")


def select_cluster(ctx: DeletionContext, rho: float, rng: np.random.Generator) -> np.ndarray:
    """Correlated requests from one region of feature space: pick a random k-means
    centroid and delete the training points nearest to it."""
    center = ctx.centers[rng.integers(len(ctx.centers))]
    dist = ((ctx.X - center) ** 2).sum(axis=1)
    return np.argsort(dist, kind="stable")[: n_delete(len(ctx.y), rho)]


def select_hardness(ctx: DeletionContext, rho: float, rng: np.random.Generator) -> np.ndarray:
    """Delete the highest-loss (hardest / atypical) points. Deterministic."""
    return np.argsort(-ctx.losses, kind="stable")[: n_delete(len(ctx.y), rho)]


def select_influence(ctx: DeletionContext, rho: float, rng: np.random.Generator) -> np.ndarray:
    """Delete the points with the largest self-influence. Deterministic."""
    return np.argsort(-ctx.self_influence, kind="stable")[: n_delete(len(ctx.y), rho)]


@dataclass(frozen=True)
class Strategy:
    select: Callable[[DeletionContext, float, np.random.Generator], np.ndarray]
    stochastic: bool
    label: str


# Order matters: it fixes seeds and plotting order. Append new strategies at the end.
STRATEGIES: dict[str, Strategy] = {
    "random": Strategy(select_random, True, "Random"),
    "group": Strategy(select_group, True, "Group"),
    "group_label": Strategy(select_group_label, True, "Group + label"),
    "cluster": Strategy(select_cluster, True, "Cluster"),
    "hardness": Strategy(select_hardness, False, "High loss"),
    "influence": Strategy(select_influence, False, "High influence"),
}
STRATEGY_IDS = {name: i for i, name in enumerate(STRATEGIES)}


def deletion_rng(split_id: int, strategy: str, rho: float, rep: int) -> np.random.Generator:
    """Independent, reproducible stream per (split, strategy, rho, rep)."""
    return np.random.default_rng([split_id, STRATEGY_IDS[strategy], int(round(rho * 10_000)), rep])


def select(strategy: str, ctx: DeletionContext, rho: float, rng: np.random.Generator) -> np.ndarray:
    idx = STRATEGIES[strategy].select(ctx, rho, rng)
    return np.sort(np.asarray(idx, dtype=np.int64))
