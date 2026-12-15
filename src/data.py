"""Dataset loading, train/test splitting and preprocessing.

Conventions used throughout the project
---------------------------------------
* ``y = 1`` is the favourable outcome
  (Adult: income >50K; COMPAS: no recidivism within two years).
* ``g = 1`` marks the protected / targeted group
  (Adult: Female; COMPAS: African-American).
* The attribute that defines ``g`` is NOT a model input unless
  ``include_sensitive=True``; it is only used for selection and evaluation.
* Preprocessing (one-hot encoding, scaling) is fitted once on the full
  training set D of each split and then frozen, so that every model trained on
  a reduced set D \\ D_del sees exactly the same feature map. This isolates the
  effect of deletion on the *model* from its effect on the encoding.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("adult", "compas")

ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
    "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
    "hours-per-week", "native-country", "income",
]
COMPAS_URL = (
    "https://raw.githubusercontent.com/propublica/compas-analysis/master/"
    "compas-scores-two-years.csv"
)


def default_data_dir() -> Path:
    """Return ``<repo>/data`` if it holds the data, else ``<repo>/../data``."""
    for cand in (REPO_ROOT / "data", REPO_ROOT.parent / "data"):
        if (cand / "adult" / "adult.data").exists() or (cand / "compas-scores-two-years.csv").exists():
            return cand
    return REPO_ROOT / "data"


@dataclass
class Dataset:
    name: str
    features: pd.DataFrame        # raw (unencoded) model inputs, one row per individual
    y: np.ndarray                 # int {0,1}; 1 = favourable outcome
    g: np.ndarray                 # int {0,1}; 1 = protected group
    categorical: list[str]
    numerical: list[str]
    group_names: tuple[str, str]  # (label of g=0, label of g=1)


@dataclass
class Split:
    split_id: int
    X_train: np.ndarray
    y_train: np.ndarray
    g_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    g_test: np.ndarray
    idx_train: np.ndarray         # row positions in Dataset.features
    idx_test: np.ndarray
    feature_names: list[str]


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def load_adult(data_dir: Path, include_sensitive: bool = False) -> Dataset:
    """UCI Adult: adult.data + adult.test merged (48,842 rows).

    Missing values ('?') are kept as an explicit 'Missing' category instead of
    dropping the 3,620 affected rows, because dropping them would remove
    individuals non-randomly.
    """
    path = Path(data_dir) / "adult"
    read = dict(header=None, names=ADULT_COLUMNS, skipinitialspace=True, na_values="?")
    train = pd.read_csv(path / "adult.data", **read)
    test = pd.read_csv(path / "adult.test", skiprows=1, **read)  # first line is a comment
    df = pd.concat([train, test], ignore_index=True).dropna(how="all")
    df["income"] = df["income"].str.rstrip(".")                 # adult.test labels end with '.'
    df = df.reset_index(drop=True)

    y = (df["income"] == ">50K").to_numpy(dtype=int)
    g = (df["sex"] == "Female").to_numpy(dtype=int)

    categorical = ["workclass", "marital-status", "occupation", "relationship", "race", "native-country"]
    if include_sensitive:
        categorical.append("sex")
    numerical = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]

    feats = df[categorical + numerical].copy()
    feats[categorical] = feats[categorical].fillna("Missing")
    for col in ("capital-gain", "capital-loss"):                # heavy right tail
        feats[col] = np.log1p(feats[col])
    return Dataset("adult", feats, y, g, categorical, numerical, ("Male", "Female"))


def load_compas(data_dir: Path, include_sensitive: bool = False) -> Dataset:
    """ProPublica COMPAS two-year file, ProPublica filters, AA + Caucasian (5,278 rows).

    COMPAS's own outputs (decile_score, score_text, ...) are never used as features.
    """
    df = pd.read_csv(Path(data_dir) / "compas-scores-two-years.csv")
    keep = (
        df["days_b_screening_arrest"].between(-30, 30)
        & (df["is_recid"] != -1)
        & (df["c_charge_degree"] != "O")
        & df["score_text"].notna()
        & (df["score_text"] != "N/A")
    )
    df = df[keep]
    df = df[df["race"].isin(["African-American", "Caucasian"])].reset_index(drop=True)

    y = (1 - df["two_year_recid"]).to_numpy(dtype=int)          # 1 = did not reoffend (favourable)
    g = (df["race"] == "African-American").to_numpy(dtype=int)

    categorical = ["sex", "c_charge_degree"]
    if include_sensitive:
        categorical.append("race")
    numerical = ["age", "priors_count", "juv_fel_count", "juv_misd_count", "juv_other_count"]
    feats = df[categorical + numerical].copy()
    return Dataset("compas", feats, y, g, categorical, numerical, ("Caucasian", "African-American"))


def load_dataset(name: str, data_dir: Path | None = None, include_sensitive: bool = False) -> Dataset:
    data_dir = Path(data_dir) if data_dir is not None else default_data_dir()
    if name == "adult":
        return load_adult(data_dir, include_sensitive)
    if name == "compas":
        return load_compas(data_dir, include_sensitive)
    raise ValueError(f"unknown dataset {name!r}; choose from {DATASETS}")


# --------------------------------------------------------------------------- #
# Splitting + frozen preprocessing
# --------------------------------------------------------------------------- #
def make_split(ds: Dataset, split_id: int, test_size: float = 0.25) -> Split:
    """Stratified (by y x g) train/test split; preprocessing fitted on the training part only."""
    idx = np.arange(len(ds.y))
    strata = 2 * ds.y + ds.g
    idx_tr, idx_te = train_test_split(idx, test_size=test_size, random_state=split_id, stratify=strata)
    idx_tr, idx_te = np.sort(idx_tr), np.sort(idx_te)

    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                                  sparse_output=False), ds.categorical),
            ("num", StandardScaler(), ds.numerical),
        ]
    )
    X_tr = pre.fit_transform(ds.features.iloc[idx_tr]).astype(np.float64)
    X_te = pre.transform(ds.features.iloc[idx_te]).astype(np.float64)
    return Split(
        split_id=split_id,
        X_train=X_tr, y_train=ds.y[idx_tr], g_train=ds.g[idx_tr],
        X_test=X_te, y_test=ds.y[idx_te], g_test=ds.g[idx_te],
        idx_train=idx_tr, idx_test=idx_te,
        feature_names=list(pre.get_feature_names_out()),
    )
