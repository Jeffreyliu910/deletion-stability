"""Run the deletion experiment grid.

For every train/test split:
  1. fit the original model f0 on the full training set D (seed 0);
  2. seed-only baseline: refit on D with other seeds (no deletion);
  3. for every strategy x rho x rep: choose D_del, retrain on D \\ D_del
     (exact unlearning), and compare with f0 on the fixed test set;
  4. optionally (--newton, LR only) apply one-step Newton unlearning to f0
     and compare it with both f0 and the exact retrain.

Outputs in <out>/<dataset>/ (or <out>/quick/<dataset>/ with --quick):
  metrics_split<k>_<model>.csv  one row per run (see src/metrics.py)
  preds_split<k>_<model>.npz    p0, y, g and every retrained model's test probabilities
  deletions_split<k>.npz        the deleted training indices of every run
  run_config.json               arguments and library versions

Example:
  python run_grid.py --dataset adult --models lr --newton
  python run_grid.py --dataset adult --models mlp
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from src.data import DATASETS, REPO_ROOT, load_dataset, make_split
from src.deletion import STRATEGIES, InfeasibleDeletion, build_context, deletion_rng, select
from src.metrics import compare
from src.train import MODEL_NAMES, fit, newton_unlearn, predict_proba

RETRAIN_SEED_OFFSET = 1000


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=DATASETS, default="adult")
    ap.add_argument("--data-dir", type=Path, default=None, help="default: <repo>/data or <repo>/../data")
    ap.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=["lr"])
    ap.add_argument("--strategies", nargs="+", choices=list(STRATEGIES), default=list(STRATEGIES))
    ap.add_argument("--rhos", nargs="+", type=float, default=[0.01, 0.05, 0.10, 0.20],
                    help="deletion fractions of the training set")
    ap.add_argument("--splits", nargs="+", type=int, default=[0, 1, 2, 3, 4],
                    help="train/test split ids; run subsets in parallel terminals if you like")
    ap.add_argument("--reps", type=int, default=10, help="repetitions per stochastic strategy")
    ap.add_argument("--seed-reps", type=int, default=10, help="seed-only retrains on the full data")
    ap.add_argument("--retrain-seed", choices=["vary", "fixed"], default="vary",
                    help="vary: retrain with seed 1000+rep (realistic); fixed: reuse f0's seed 0")
    ap.add_argument("--newton", action="store_true", help="also run one-step Newton unlearning (lr only)")
    ap.add_argument("--test-size", type=float, default=0.25)
    ap.add_argument("--n-clusters", type=int, default=20)
    ap.add_argument("--include-sensitive", action="store_true", help="use the group attribute as a feature")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results")
    ap.add_argument("--quick", action="store_true", help="tiny grid for smoke tests (1 split, 2 reps)")
    args = ap.parse_args(argv)
    if args.quick:
        args.splits, args.reps, args.seed_reps, args.rhos = [0], 2, 2, [0.05, 0.10]
        args.out = args.out / "quick"
    return args


def save_deletions(path: Path, configs: list[tuple]) -> None:
    keys = np.array([f"{s}|{rho:g}|{rep}" for s, rho, rep, _ in configs])
    lens = np.array([len(idx) for *_, idx in configs], dtype=np.int64)
    flat = np.concatenate([idx for *_, idx in configs]) if configs else np.zeros(0, np.int64)
    np.savez_compressed(path, keys=keys, offsets=np.concatenate([[0], np.cumsum(lens)]), flat=flat)


def run_split(args, ds, split_id: int, out_dir: Path) -> None:
    t_split = time.time()
    sp = make_split(ds, split_id, args.test_size)
    Xtr, ytr, gtr = sp.X_train, sp.y_train, sp.g_train
    print(f"\n[split {split_id}] n_train={len(ytr)} n_test={len(sp.y_test)} d={Xtr.shape[1]}", flush=True)

    # Reference LR (= f0 for model 'lr') drives hardness/influence selection for every model.
    ref_lr = fit("lr", Xtr, ytr, seed=0)
    ctx = build_context(Xtr, ytr, gtr, ref_lr, n_clusters=args.n_clusters, seed=split_id)

    configs = []  # (strategy, rho, rep, del_idx), shared across models
    for strat in args.strategies:
        n_reps = args.reps if STRATEGIES[strat].stochastic else 1
        for rho in args.rhos:
            try:
                for rep in range(n_reps):
                    configs.append((strat, rho, rep, select(strat, ctx, rho, deletion_rng(split_id, strat, rho, rep))))
            except InfeasibleDeletion as e:
                print(f"  skip {strat} rho={rho:g}: {e}")
    save_deletions(out_dir / f"deletions_split{split_id}.npz", configs)

    for model_name in args.models:
        t0 = time.time()
        f0 = ref_lr if model_name == "lr" else fit(model_name, Xtr, ytr, seed=0)
        p0 = predict_proba(f0, sp.X_test)
        rows, keys, preds = [], [], []

        def record(strategy, rho, rep, unlearn, idx, p1, **extra):
            row = dict(dataset=ds.name, split=split_id, model=model_name, strategy=strategy, rho=rho,
                       rep=rep, unlearn=unlearn, n_train=len(ytr), n_del=len(idx),
                       del_share_g1=float(gtr[idx].mean()) if len(idx) else np.nan,
                       del_share_y1=float(ytr[idx].mean()) if len(idx) else np.nan)
            row.update(compare(sp.y_test, sp.g_test, p0, p1))
            row.update(extra)
            rows.append(row)
            keys.append(f"{strategy}|{rho:g}|{rep}|{unlearn}")
            preds.append(p1.astype(np.float32))

        empty = np.zeros(0, dtype=np.int64)
        for r in range(args.seed_reps):  # ordinary training variability, no deletion
            f1 = fit(model_name, Xtr, ytr, seed=RETRAIN_SEED_OFFSET + r)
            record("seed_only", 0.0, r, "exact", empty, predict_proba(f1, sp.X_test))

        for strat, rho, rep, idx in configs:
            keep = np.ones(len(ytr), dtype=bool)
            keep[idx] = False
            seed = RETRAIN_SEED_OFFSET + rep if args.retrain_seed == "vary" else 0
            p1 = predict_proba(fit(model_name, Xtr[keep], ytr[keep], seed=seed), sp.X_test)
            record(strat, rho, rep, "exact", idx, p1)
            if args.newton and model_name == "lr":
                pn = predict_proba(newton_unlearn(f0, Xtr, ytr, idx), sp.X_test)
                record(strat, rho, rep, "newton", idx, pn,
                       flip_vs_exact=float(np.mean((pn >= 0.5) != (p1 >= 0.5))),
                       mean_abs_dp_vs_exact=float(np.mean(np.abs(pn - p1))))

        df = pd.DataFrame(rows)
        df.to_csv(out_dir / f"metrics_split{split_id}_{model_name}.csv", index=False)
        np.savez_compressed(out_dir / f"preds_split{split_id}_{model_name}.npz",
                            p0=p0.astype(np.float32), y=sp.y_test, g=sp.g_test, idx_test=sp.idx_test,
                            keys=np.array(keys), preds=np.stack(preds))
        ex = df[df.unlearn == "exact"]
        summary = ex.groupby(["strategy", "rho"])[["delta_acc", "flip_rate"]].mean().mul(100).round(2)
        print(f"  [{model_name}] {len(df)} runs in {time.time() - t0:.0f}s  "
              f"(acc0={df.acc0.iloc[0]:.4f}); mean delta_acc / flip_rate in %:")
        print("   " + summary.to_string().replace("\n", "\n   "))
    print(f"[split {split_id}] done in {time.time() - t_split:.0f}s", flush=True)


def main(argv=None):
    args = parse_args(argv)
    ds = load_dataset(args.dataset, args.data_dir, args.include_sensitive)
    out_dir = args.out / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update(n_rows=len(ds.y), python=sys.version.split()[0], platform=platform.platform(),
                  numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
                  started=time.strftime("%Y-%m-%d %H:%M:%S"))
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2))
    print(f"dataset={ds.name} rows={len(ds.y)} group1={ds.group_names[1]} share={ds.g.mean():.3f} "
          f"positive_rate={ds.y.mean():.3f} -> {out_dir}")
    for split_id in args.splits:
        run_split(args, ds, split_id, out_dir)


if __name__ == "__main__":
    main()
