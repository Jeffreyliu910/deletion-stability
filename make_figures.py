"""Figures and tables for the report, built from the outputs of run_grid.py.

  python make_figures.py --dataset adult --model lr            # main results
  python make_figures.py --dataset adult --model lr --distance # + distance analysis (split 0)
  python make_figures.py --dataset adult --model lr --quick    # from a --quick run

Writes to figures/ (PDF for LaTeX + PNG preview) and tables/ (CSV + LaTeX):
  fig1_acc_flip     delta accuracy and flip rate vs deletion fraction, per strategy
  fig2_margin       flip probability vs the original model's margin |p0 - 0.5|
  fig3_groups       flip rate per group at one deletion fraction
  fig4_distance     flip rate vs distance to the deleted set (--distance)
  table1            main table at one deletion fraction, with excess flip rate vs random
  newton            approximate (Newton) vs exact unlearning, if run with --newton

Uncertainty: the unit of replication is the train/test split. Runs are first
averaged within a split, then 95% t-intervals are taken across splits, and the
excess flip rate over random deletion is tested with a paired t-test across splits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from src.data import DATASETS, REPO_ROOT, load_dataset, make_split  # noqa: E402
from src.deletion import STRATEGIES  # noqa: E402

# Light-surface chart palette (validated for colour-vision deficiency, adjacent pairs).
# Random deletion is the null baseline, so it is drawn as a neutral dashed line.
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STYLE = {  # strategy -> (colour, marker, linestyle); markers give a non-colour channel
    "random": ("#8a8a8a", "o", "--"),
    "group": ("#257de0", "s", "-"),
    "group_label": ("#f47230", "^", "-"),
    "cluster": ("#00b894", "D", "-"),
    "hardness": ("#f2a600", "v", "-"),
    "influence": ("#ee7fac", "P", "-"),
}
GROUP_COLORS = ("#257de0", "#f47230")
MARGIN_BINS = np.array([0.0, 0.05, 0.10, 0.20, 0.30, 0.50])


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.6,
        "lines.linewidth": 1.6, "lines.markersize": 4.5,
        "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def save(fig, path: Path) -> None:
    for ext in (".pdf", ".png"):
        fig.savefig(path.with_suffix(ext))
    plt.close(fig)
    print(f"  wrote {path.with_suffix('.pdf')}")


def strategies_in(df: pd.DataFrame) -> list[str]:
    present = set(df["strategy"])
    return [s for s in STRATEGIES if s in present]


def mean_ci(x) -> tuple[float, float]:
    """Mean and half-width of a 95% t-interval (nan half-width if n < 2)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan
    if len(x) < 2:
        return float(x.mean()), np.nan
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def per_split(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Average repetitions within each split (the unit of replication)."""
    return df.groupby(["strategy", "rho", "split"], as_index=False)[cols].mean()


def load_metrics(res_dir: Path, model: str) -> pd.DataFrame:
    files = sorted(res_dir.glob(f"metrics_split*_{model}.csv"))
    if not files:
        raise SystemExit(f"No metrics for model '{model}' in {res_dir}. Run run_grid.py first.")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


# --------------------------------------------------------------------------- #
# Figure 1: accuracy barely moves, flips depend on the strategy
# --------------------------------------------------------------------------- #
def fig_acc_flip(df: pd.DataFrame, out: Path) -> None:
    ex = df[(df.unlearn == "exact") & (df.strategy != "seed_only")]
    ps = per_split(ex, ["delta_acc", "flip_rate"])
    fig, axes = plt.subplots(1, 2, figsize=(6.7, 2.3))
    for strat in strategies_in(ps):
        color, marker, ls = STYLE[strat]
        sub = ps[ps.strategy == strat]
        rhos = np.sort(sub.rho.unique())
        for ax, col in zip(axes, ("delta_acc", "flip_rate")):
            m, h = np.array([mean_ci(sub.loc[sub.rho == r, col]) for r in rhos]).T * 100
            ax.plot(rhos * 100, m, color=color, marker=marker, ls=ls, label=STRATEGIES[strat].label)
            if not np.all(np.isnan(h)):
                ax.fill_between(rhos * 100, m - h, m + h, color=color, alpha=0.15, lw=0)
    seed = df[df.strategy == "seed_only"]
    if len(seed) and seed.flip_rate.mean() > 0:
        axes[1].axhline(seed.flip_rate.mean() * 100, color=INK2, ls=":", lw=1.2, label="Seed only (no deletion)")
    axes[0].axhline(0, color=AXIS, lw=0.8, zorder=0)
    ticks = np.sort(ps.rho.unique()) * 100
    for ax in axes:
        ax.set_xticks(ticks)
        ax.set_xlabel(r"Deletion fraction $\rho$ (%)")
    axes[0].set_ylabel(r"$\Delta$ accuracy vs. $f_0$ (pp)")
    axes[1].set_ylabel(r"Flip rate vs. $f_0$ (%)")
    axes[0].set_title("(a) Aggregate accuracy", loc="left")
    axes[1].set_title("(b) Individual predictions that flip", loc="left")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout()
    save(fig, out)


# --------------------------------------------------------------------------- #
# Table 1: everything at one deletion fraction
# --------------------------------------------------------------------------- #
TABLE_COLS = ["delta_acc", "flip_rate", "harmful_flip_rate", "flip_rate_g0", "flip_rate_g1",
              "delta_dp_gap", "delta_eo_gap"]


def table_main(df: pd.DataFrame, rho: float, group_names: tuple[str, str], out: Path) -> pd.DataFrame:
    ex = df[df.unlearn == "exact"]
    ps = per_split(ex[np.isclose(ex.rho, rho)], TABLE_COLS)
    rand = ps[ps.strategy == "random"].set_index("split")
    rows = []
    for strat in strategies_in(ps):
        sub = ps[ps.strategy == strat].set_index("split")
        row = {"strategy": strat, "label": STRATEGIES[strat].label, "n_splits": len(sub)}
        for c in TABLE_COLS:
            row[c], row[c + "_ci"] = mean_ci(sub[c])
        if strat != "random" and len(rand):
            common = sub.index.intersection(rand.index)
            diff = sub.loc[common, "flip_rate"] - rand.loc[common, "flip_rate"]
            row["excess_fr"], row["excess_fr_ci"] = mean_ci(diff)
            row["excess_fr_p"] = float(stats.ttest_1samp(diff, 0).pvalue) if len(diff) > 1 else np.nan
        rows.append(row)
    seed = per_split(ex[ex.strategy == "seed_only"], TABLE_COLS)
    if len(seed):
        row = {"strategy": "seed_only", "label": "Seed only", "n_splits": len(seed)}
        for c in TABLE_COLS:
            row[c], row[c + "_ci"] = mean_ci(seed[c])
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(out.with_suffix(".csv"), index=False)

    def cell(r, c, ci=False):
        v = r.get(c, np.nan)
        if pd.isna(v):
            return "--"
        s = f"{100 * v:.2f}"
        h = r.get(c + "_ci", np.nan)
        return s + (f"$\\pm${100 * h:.2f}" if ci and not pd.isna(h) else "")

    g0, g1 = group_names
    lines = [
        "% Auto-generated by make_figures.py. All values in percent / percentage points;",
        f"% mean over splits (+- 95% t-interval), deletion fraction rho = {rho:g}.",
        "\\begin{table}[t]", "\\centering", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{lrrrrrrrr}", "\\toprule",
        f"Strategy & $\\Delta$Acc & FR & Harmful FR & FR {g0} & FR {g1} & $\\Delta$DP & $\\Delta$EO & Excess FR \\\\",
        "\\midrule",
    ]
    for _, r in tab.iterrows():
        excess = cell(r, "excess_fr", ci=True)
        if not pd.isna(r.get("excess_fr_p", np.nan)):
            excess += f" ($p$={r['excess_fr_p']:.3f})"
        lines.append(" & ".join([
            r["label"], cell(r, "delta_acc", True), cell(r, "flip_rate", True), cell(r, "harmful_flip_rate"),
            cell(r, "flip_rate_g0"), cell(r, "flip_rate_g1"), cell(r, "delta_dp_gap"), cell(r, "delta_eo_gap"),
            excess if r["strategy"] not in ("random", "seed_only") else "--",
        ]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              f"\\caption{{[Edit me] Deletion of $\\rho={100 * rho:g}\\%$ of the training set. "
              "FR: flip rate vs.\\ the original model; Excess FR: FR minus random deletion of equal size "
              "(paired across splits).}",
              "\\label{tab:main}", "\\end{table}"]
    out.with_suffix(".tex").write_text("\n".join(lines) + "\n")
    print(f"  wrote {out.with_suffix('.tex')}")
    return tab


# --------------------------------------------------------------------------- #
# Figure 2: who flips? -- margin of the original model
# --------------------------------------------------------------------------- #
def _runs(z, strat: str, rho: float, unlearn: str = "exact") -> list[int]:
    out = []
    for i, k in enumerate(z["keys"]):
        s, r, _rep, u = str(k).split("|")
        if s == strat and np.isclose(float(r), rho) and u == unlearn:
            out.append(i)
    return out


def fig_margin(res_dir: Path, model: str, rho: float, out: Path) -> None:
    files = sorted(res_dir.glob(f"preds_split*_{model}.npz"))
    per_strat: dict[str, list[np.ndarray]] = {s: [] for s in STRATEGIES}
    n_bins = len(MARGIN_BINS) - 1
    for f in files:
        z = np.load(f)
        p0, P = z["p0"], z["preds"]
        b = np.clip(np.digitize(np.abs(p0 - 0.5), MARGIN_BINS) - 1, 0, n_bins - 1)
        for strat in STRATEGIES:
            sel = _runs(z, strat, rho)
            if not sel:
                continue
            fr_point = ((P[sel] >= 0.5) != (p0 >= 0.5)[None, :]).mean(axis=0)
            per_strat[strat].append(np.array([fr_point[b == k].mean() if np.any(b == k) else np.nan
                                              for k in range(n_bins)]))
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    x = np.arange(n_bins)
    for strat, arrs in per_strat.items():
        if not arrs:
            continue
        color, marker, ls = STYLE[strat]
        ax.plot(x, np.nanmean(np.vstack(arrs), axis=0) * 100, color=color, marker=marker, ls=ls,
                label=STRATEGIES[strat].label)
    ax.set_xticks(x, [f"{lo:.2f}–{hi:.2f}" for lo, hi in zip(MARGIN_BINS[:-1], MARGIN_BINS[1:])])
    ax.set_xlabel(r"Original margin $|p_0(x) - 0.5|$")
    ax.set_ylabel("Flip rate (%)")
    ax.set_title(rf"Flips by confidence of $f_0$ ($\rho$={100 * rho:g}%)", loc="left")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, out)


# --------------------------------------------------------------------------- #
# Figure 3: group-wise flip rates
# --------------------------------------------------------------------------- #
def fig_groups(df: pd.DataFrame, rho: float, group_names: tuple[str, str], out: Path) -> None:
    ex = df[(df.unlearn == "exact") & np.isclose(df.rho, rho)]
    ps = per_split(ex, ["flip_rate_g0", "flip_rate_g1"])
    strats = strategies_in(ps)
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    x = np.arange(len(strats))
    width = 0.38
    for j, (col, name) in enumerate(zip(("flip_rate_g0", "flip_rate_g1"), group_names)):
        stats_ = np.array([mean_ci(ps.loc[ps.strategy == s, col]) for s in strats]) * 100
        pos = x + (j - 0.5) * (width + 0.02)
        ax.bar(pos, stats_[:, 0], width=width, color=GROUP_COLORS[j], label=name, edgecolor="white", linewidth=0.8)
        if not np.all(np.isnan(stats_[:, 1])):
            ax.errorbar(pos, stats_[:, 0], yerr=stats_[:, 1], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=1.5)
    ax.set_xticks(x, [STRATEGIES[s].label for s in strats], rotation=25, ha="right")
    ax.set_ylabel("Flip rate (%)")
    ax.set_title(rf"Flip rate by group ($\rho$={100 * rho:g}%)", loc="left")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, out)


# --------------------------------------------------------------------------- #
# Figure 4: flips concentrate near the deleted points? (split 0, rep 0)
# --------------------------------------------------------------------------- #
def fig_distance(res_dir: Path, model: str, rho: float, dataset: str, out: Path) -> None:
    from sklearn.neighbors import NearestNeighbors

    cfg = json.loads((res_dir / "run_config.json").read_text())
    ds = load_dataset(dataset, cfg.get("data_dir") if cfg.get("data_dir") != "None" else None,
                      cfg.get("include_sensitive", False))
    sp = make_split(ds, 0, cfg.get("test_size", 0.25))
    dels = np.load(res_dir / "deletions_split0.npz")
    z = np.load(res_dir / f"preds_split0_{model}.npz")
    dkeys = [str(k) for k in dels["keys"]]
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    for strat in STRATEGIES:
        key = f"{strat}|{rho:g}|0"
        sel = _runs(z, strat, rho)
        if key not in dkeys or not sel:
            continue
        i = dkeys.index(key)
        idx = dels["flat"][dels["offsets"][i]:dels["offsets"][i + 1]]
        dist = NearestNeighbors(n_neighbors=1).fit(sp.X_train[idx]).kneighbors(sp.X_test)[0][:, 0]
        flip = (z["preds"][sel[0]] >= 0.5) != (z["p0"] >= 0.5)
        dec = pd.qcut(dist, 10, labels=False, duplicates="drop")
        fr = pd.Series(flip).groupby(dec).mean() * 100
        color, marker, ls = STYLE[strat]
        ax.plot(fr.index + 1, fr.values, color=color, marker=marker, ls=ls, label=STRATEGIES[strat].label)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel(r"Distance decile to $D_{del}$ (1 = closest)")
    ax.set_ylabel("Flip rate (%)")
    ax.set_title(rf"Flips vs. proximity to $D_{{del}}$ ($\rho$={100 * rho:g}%, split 0)", loc="left")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    fig.tight_layout()
    save(fig, out)


def newton_summary(df: pd.DataFrame, out: Path) -> None:
    nw = df[df.unlearn == "newton"]
    if nw.empty:
        return
    summ = (nw.groupby(["strategy", "rho"])[["delta_acc", "flip_rate", "flip_vs_exact", "mean_abs_dp_vs_exact"]]
            .mean().mul(100).round(3))
    summ.to_csv(out.with_suffix(".csv"))
    print(f"  wrote {out.with_suffix('.csv')}  (values x100)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=DATASETS, default="adult")
    ap.add_argument("--model", default="lr")
    ap.add_argument("--rho", type=float, default=0.10, help="deletion fraction for Table 1 / Fig. 2-4")
    ap.add_argument("--results", type=Path, default=REPO_ROOT / "results")
    ap.add_argument("--quick", action="store_true", help="read results/quick/<dataset>")
    ap.add_argument("--distance", action="store_true", help="also make the distance figure (slower)")
    args = ap.parse_args()

    res_dir = args.results / ("quick" if args.quick else "") / args.dataset
    sub = Path("quick") if args.quick else Path()
    fig_dir, tab_dir = REPO_ROOT / "figures" / sub, REPO_ROOT / "tables" / sub
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    setup_style()

    df = load_metrics(res_dir, args.model)
    group_names = ("Caucasian", "African-American") if args.dataset == "compas" else ("Male", "Female")
    stem = f"{args.dataset}_{args.model}"
    print(f"{len(df)} runs from {res_dir}")

    fig_acc_flip(df, fig_dir / f"{stem}_fig1_acc_flip")
    tab = table_main(df, args.rho, group_names, tab_dir / f"{stem}_table1")
    fig_margin(res_dir, args.model, args.rho, fig_dir / f"{stem}_fig2_margin")
    fig_groups(df, args.rho, group_names, fig_dir / f"{stem}_fig3_groups")
    if args.distance:
        fig_distance(res_dir, args.model, args.rho, args.dataset, fig_dir / f"{stem}_fig4_distance")
    newton_summary(df, tab_dir / f"{stem}_newton")

    show = tab.set_index("label")[["delta_acc", "flip_rate", "harmful_flip_rate", "flip_rate_g0",
                                    "flip_rate_g1"] + (["excess_fr", "excess_fr_p"] if "excess_fr" in tab else [])]
    print(f"\nTable 1 (rho={args.rho:g}; rates x100, p-values raw):")
    print(show.assign(**{c: show[c] * 100 for c in show if c != "excess_fr_p"}).round(3).to_string())


if __name__ == "__main__":
    main()
