# Individual-level prediction stability under training-data deletion

Code for the ECE750T final project. It asks whether *which* training points
are deleted (as in machine-unlearning requests) changes individual predictions
more than ordinary deletion does, even when aggregate accuracy stays the same.

For each train/test split the pipeline fits an original model `f0` on the full
training set `D`, deletes a set `D_del` chosen by one of several strategies,
retrains on `D \ D_del` (exact unlearning), and compares the two models on a
fixed test set: accuracy, flip rate, harmful flips, `|Δp|`, group-wise flip
rates and group-fairness gaps.

## Setup

Python 3.10+.

```bash
pip install -r requirements.txt
```

Data (not included in the repo). Put the files in `data/`, either in this
repository or in its parent folder:

```
data/adult/adult.data
data/adult/adult.test
data/compas-scores-two-years.csv
```

```bash
mkdir -p data/adult
curl -L -o data/adult.zip https://archive.ics.uci.edu/static/public/2/adult.zip
unzip -o data/adult.zip -d data/adult
curl -L -o data/compas-scores-two-years.csv https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv
```

Sources: [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult),
[ProPublica COMPAS analysis](https://github.com/propublica/compas-analysis).

## Reproduce

```bash
python sanity_check.py --dataset adult        # 6 checks, ~40 s
python sanity_check.py --dataset compas

python run_grid.py --dataset adult  --models lr --newton     # ~20 min on a laptop
python run_grid.py --dataset compas --models lr mlp --newton # a few minutes
python run_grid.py --dataset adult  --models mlp             # full grid, ~20 min

python make_figures.py --dataset adult  --model lr --distance
python make_figures.py --dataset compas --model lr
python make_figures.py --dataset compas --model mlp
python make_figures.py --dataset adult  --model mlp

python make_report_tables.py   # LaTeX tables of the report -> ../final-report/tables/
```

The report's results were produced with Python 3.14.3, NumPy 2.5.5, pandas 3.1.2 and
scikit-learn 1.10.0. Run the Adult MLP grid after the Adult LR grid: both write
`results/adult/run_config.json`, which then records only the last run's arguments.

`--quick` (on both `run_grid.py` and `make_figures.py`) runs a tiny grid for
smoke tests and writes to `results/quick/`, `figures/quick/`, `tables/quick/`.
Splits can be run in parallel terminals with `--splits 0 1`, `--splits 2 3`, ...

## Experimental design

| Component | Choice |
|---|---|
| Datasets | Adult (48,842 rows; group = Female), COMPAS (ProPublica filters, African-American + Caucasian, 5,278 rows; group = African-American) |
| Labels | `y = 1` is the favourable outcome (income >50K; no two-year recidivism) |
| Features | The group attribute is not a model input (`--include-sensitive` to change). COMPAS scores are never used. Adult missing values become a `Missing` category |
| Preprocessing | One-hot + standardisation, fitted on `D` of each split and frozen |
| Models | L2 logistic regression (`C=1`, convex, seed-invariant); MLP (64, 32); optional gradient boosting. Hyperparameters fixed across conditions |
| Deletion fractions | ρ ∈ {1, 5, 10, 20}% of the training set |
| Splits / repetitions | 5 stratified 75/25 splits × 10 repetitions per stochastic strategy |
| Unlearning | Exact retraining; optional one-step Newton update for LR (`--newton`) |

Deletion strategies (`src/deletion.py`), all at the same budget `round(ρ·n)`:

| Strategy | Deletes | Scenario |
|---|---|---|
| `random` | uniform sample | null baseline: any deletion of this size |
| `group` | sample from `g = 1` | one group exercises the right to erasure more |
| `group_label` | sample from `g = 1, y = 1` | requests come from favourable-outcome members (Adult: feasible only at ρ = 1%) |
| `cluster` | nearest points to a random k-means centroid | correlated requests from one community/region |
| `hardness` | highest log-loss under the reference LR | atypical / hard points are removed |
| `influence` | highest self-influence under the reference LR | most influential points are removed |

Deletion sets are chosen from a reference LR and k-means fitted on `D`, and the
same sets are reused for every model.

Baselines. L2 logistic regression is strictly convex, so retraining it with a
different seed gives the same model (`sanity_check.py` verifies flip rate 0).
The seed-only baseline is therefore uninformative for LR, and the null for
"ordinary variability" is random deletion of the same size. The reported
quantity is the excess flip rate, `FR(strategy) − FR(random)`. For the MLP the
seed-only baseline is also reported, because seeds alone change predictions.

Statistics. The unit of replication is the split: runs are averaged within a
split, 95% t-intervals are taken across splits, and the excess flip rate is
tested with a paired t-test across splits.

## Outputs

| File | Content |
|---|---|
| `results/<dataset>/metrics_split<k>_<model>.csv` | one row per run; columns documented in `src/metrics.py` |
| `results/<dataset>/preds_split<k>_<model>.npz` | `p0`, `y`, `g` and the test probabilities of every retrained model |
| `results/<dataset>/deletions_split<k>.npz` | deleted training indices of every run |
| `figures/<dataset>_<model>_fig*.pdf` | Fig. 1 accuracy vs flips, Fig. 2 flips by margin, Fig. 3 flips by group, Fig. 4 flips by distance to `D_del` |
| `tables/<dataset>_<model>_table1.{tex,csv}` | main table at ρ = 10% (`\input` it in LaTeX) |
| `tables/<dataset>_<model>_newton.csv` | Newton vs exact unlearning |

## Layout

```
src/data.py       loading, splits, frozen preprocessing
src/deletion.py   deletion strategies
src/train.py      models; LR Hessian, self-influence, Newton unlearning
src/metrics.py    accuracy, flips, |Δp|, group metrics
run_grid.py       experiment loop
make_figures.py   figures and tables
sanity_check.py   checks behind the Method section's claims
```
