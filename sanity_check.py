"""Checks that the pipeline behaves as the Method section claims.

  1. data      row counts match the documented preprocessing
  2. optimum   the fitted LR satisfies grad J ~ 0 for the objective in src/train.py
               (so self-influence and Newton unlearning use the right objective)
  3. seed      LR is seed-invariant (strictly convex) -> seed-only baseline is ~0,
               which is why random deletion of equal size is the null for LR
  4. newton    one-step Newton unlearning ~ exact retraining for a small deletion
  5. sets      deletion sets have the right size, no duplicates, right pool
  6. monotone  random-deletion flip rate grows with the deletion fraction

Usage: python sanity_check.py [--dataset adult|compas]
"""
from __future__ import annotations

import argparse

import numpy as np

from src.data import load_dataset, make_split
from src.deletion import STRATEGIES, InfeasibleDeletion, build_context, deletion_rng, n_delete, select
from src.metrics import compare
from src.train import fit, lr_gradient, lr_params, newton_unlearn, predict_proba

EXPECTED_ROWS = {"adult": 48_842, "compas": 5_278}
results = []


def check(name: str, ok: bool, detail: str) -> None:
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name:9s} {detail}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adult", choices=list(EXPECTED_ROWS))
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()

    ds = load_dataset(args.dataset, args.data_dir)
    check("data", len(ds.y) == EXPECTED_ROWS[ds.name],
          f"{len(ds.y)} rows (expected {EXPECTED_ROWS[ds.name]}), "
          f"P(y=1)={ds.y.mean():.3f}, P(g=1)={ds.g.mean():.3f}")

    sp = make_split(ds, 0)
    Xtr, ytr, gtr = sp.X_train, sp.y_train, sp.g_train
    f0 = fit("lr", Xtr, ytr, seed=0)
    theta = lr_params(f0)
    rel_grad = np.linalg.norm(lr_gradient(theta, Xtr, ytr)) / max(np.linalg.norm(theta), 1e-12)
    check("optimum", rel_grad < 1e-3, f"||grad J|| / ||theta|| = {rel_grad:.2e}")

    p0 = predict_proba(f0, sp.X_test)
    p_seed = predict_proba(fit("lr", Xtr, ytr, seed=123), sp.X_test)
    m = compare(sp.y_test, sp.g_test, p0, p_seed)
    check("seed", m["max_abs_dp"] < 1e-5 and m["flip_rate"] == 0,
          f"LR seed 0 vs 123: flip rate={m['flip_rate']:.4f}, max |dp|={m['max_abs_dp']:.1e}")

    rng = deletion_rng(0, "random", 0.01, 0)
    idx = rng.choice(len(ytr), size=n_delete(len(ytr), 0.01), replace=False)
    keep = np.ones(len(ytr), bool)
    keep[idx] = False
    p_exact = predict_proba(fit("lr", Xtr[keep], ytr[keep], seed=0), sp.X_test)
    p_newton = predict_proba(newton_unlearn(f0, Xtr, ytr, idx), sp.X_test)
    move = np.abs(p_exact - p0).max()
    err = np.abs(p_newton - p_exact).max()
    disagree = np.mean((p_newton >= 0.5) != (p_exact >= 0.5))
    check("newton", err < 0.1 * move and disagree < 0.005,
          f"1% random deletion: max|newton-exact|={err:.1e} vs max|exact-f0|={move:.1e}, "
          f"label disagreement={disagree:.4f}")

    ctx = build_context(Xtr, ytr, gtr, f0, seed=0)
    ok, notes = True, []
    for strat in STRATEGIES:
        for rho in (0.01, 0.05, 0.10, 0.20):
            try:
                d = select(strat, ctx, rho, deletion_rng(0, strat, rho, 0))
            except InfeasibleDeletion:
                notes.append(f"{strat}@{rho:g} infeasible")
                continue
            ok &= len(d) == n_delete(len(ytr), rho) and len(np.unique(d)) == len(d)
            if strat == "group":
                ok &= bool(np.all(gtr[d] == 1))
            if strat == "group_label":
                ok &= bool(np.all((gtr[d] == 1) & (ytr[d] == 1)))
    check("sets", ok, "sizes/uniqueness/pools OK" + (f"; skipped: {', '.join(notes)}" if notes else ""))

    fr = {}
    for rho in (0.01, 0.20):
        vals = []
        for rep in range(3):
            d = select("random", ctx, rho, deletion_rng(0, "random", rho, rep))
            keep = np.ones(len(ytr), bool)
            keep[d] = False
            vals.append(compare(sp.y_test, sp.g_test, p0,
                                predict_proba(fit("lr", Xtr[keep], ytr[keep], 0), sp.X_test))["flip_rate"])
        fr[rho] = float(np.mean(vals))
    check("monotone", fr[0.20] > fr[0.01],
          f"random deletion flip rate: rho=1% -> {100 * fr[0.01]:.2f}%, rho=20% -> {100 * fr[0.20]:.2f}%")

    print(f"\n{sum(results)}/{len(results)} checks passed")
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
