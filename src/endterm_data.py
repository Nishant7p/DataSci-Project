"""End-term data: population, target, the one train/test split, and the feature pipeline.

The end-term reuses the midterm snapshot and its deterministic cleaning (`prep.clean_deterministic`).
Then, in this order:

1. population: listings with a valid overall rating and 10+ reviews (the midterm's "established"
   rule), all room types;
2. target: 1 if the rating is below 4.8, Airbnb's Superhost bar (the outcome of midterm Test 2);
3. split once: 80/20 by host, stratified by the target, seed 558. A host's listings share one
   operator, copied text and correlated ratings, so they all go to one side;
4. features: every data-dependent choice (price fences, kept property types, amenity vocabulary,
   log transforms, medians, means and SDs) is fitted on the training split only and then applied
   unchanged to the test split.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold

from src import prep

MIN_REVIEWS = 10
BAR = 4.8
SPLIT_SEED = 558
N_FOLDS_SPLIT = 5          # one fold of five = 20% test

# Label leakage: the overall rating itself and its six sub-scores (averages of the same reviews),
# and the Superhost badge, which is awarded for a rating of 4.8 or more.
LEAKY = list(prep.REVIEW_SCORE_COLS) + ["host_is_superhost"]
# 2,147,483,647 (the 32-bit maximum) is a "no limit" placeholder; 1,125 is Airbnb's form maximum.
NIGHTS_COLS = ["minimum_nights", "maximum_nights", "minimum_minimum_nights", "maximum_minimum_nights",
               "minimum_maximum_nights", "maximum_maximum_nights", "minimum_nights_avg_ntm",
               "maximum_nights_avg_ntm"]
NIGHTS_CAP = 1125.0
SKEW_LOG = 1.0             # log1p a non-negative count when its training skewness exceeds this


def population(clean: pd.DataFrame) -> pd.DataFrame:
    keep = clean["review_scores_rating"].notna() & (clean["number_of_reviews"] >= MIN_REVIEWS)
    return clean.loc[keep].sort_values("id").reset_index(drop=True)


def target(pop: pd.DataFrame) -> np.ndarray:
    return (pop["review_scores_rating"] < BAR).to_numpy(dtype=np.int64)


def split_train_test(pop: pd.DataFrame, y: np.ndarray, seed: int = SPLIT_SEED):
    """80/20 split by host, stratified by the target. Returns sorted row positions."""
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS_SPLIT, shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf.split(np.zeros(len(y)), y, groups=pop["host_id"].to_numpy()))
    return np.sort(train_idx), np.sort(test_idx)


@dataclass
class FeaturePipeline:
    """Encode, drop leaky/constant columns, cap, log-transform, impute, standardise.

    `fit` sees the training rows only; `transform` applies the stored choices to any rows.
    """
    encoding: dict = field(default_factory=dict)
    columns: list = field(default_factory=list)
    log_cols: list = field(default_factory=list)
    impute_cols: list = field(default_factory=list)
    medians: dict = field(default_factory=dict)
    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    names: list = field(default_factory=list)
    dropped_constant: list = field(default_factory=list)
    keep_: np.ndarray | None = None
    duplicates: list = field(default_factory=list)

    def _base(self, df: pd.DataFrame) -> pd.DataFrame:
        capped, _ = prep.apply_outlier_caps(df, self.encoding)
        X = prep.encode(capped, self.encoding).drop(columns=LEAKY)
        X[NIGHTS_COLS] = X[NIGHTS_COLS].clip(upper=NIGHTS_CAP)
        return X

    def fit(self, train_df: pd.DataFrame) -> "FeaturePipeline":
        self.encoding = prep.fit_encoding(train_df)
        X = self._base(train_df)
        nunique = X.nunique(dropna=False)
        self.dropped_constant = nunique[nunique <= 1].index.tolist()
        X = X.drop(columns=self.dropped_constant)
        self.columns = X.columns.tolist()
        numeric = [c for c in prep.NUMERIC_FEATURES if c in X.columns]
        self.log_cols = [c for c in numeric
                         if X[c].min() >= 0 and X[c].nunique() > 2
                         and stats.skew(X[c].dropna()) > SKEW_LOG]
        X[self.log_cols] = np.log1p(X[self.log_cols])
        self.impute_cols = [c for c in self.columns if X[c].isna().any()]
        self.medians = {c: float(X[c].median()) for c in self.impute_cols}
        Z = self._finish(X)
        all_names = self.columns + [f"{c}__missing" for c in self.impute_cols]
        # Exact duplicate columns (e.g. the six nights columns are missing on the same rows, and a
        # missing price is already flagged) add nothing: keep the first copy of each.
        _, first = np.unique(Z, axis=1, return_index=True)
        self.keep_ = np.sort(first)
        kept = set(self.keep_.tolist())
        self.duplicates = [nm for i, nm in enumerate(all_names) if i not in kept]
        Z = Z[:, self.keep_]
        self.mean_ = Z.mean(axis=0)
        self.scale_ = Z.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        self.names = [all_names[i] for i in self.keep_]
        return self

    def _finish(self, X: pd.DataFrame) -> np.ndarray:
        miss = X[self.impute_cols].isna().to_numpy(dtype=np.float64)
        X = X.fillna(self.medians)
        return np.hstack([X.to_numpy(dtype=np.float64), miss])

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        X = self._base(df).reindex(columns=self.columns)
        X[self.log_cols] = np.log1p(X[self.log_cols])
        Z = self._finish(X)[:, self.keep_]
        return (Z - self.mean_) / self.scale_

    def summary(self) -> dict:
        return {"encoded_columns_before_drops": len(self.columns) + len(LEAKY) + len(self.dropped_constant),
                "leaky_dropped": LEAKY, "constant_dropped": self.dropped_constant,
                "log1p_columns": self.log_cols, "imputed_columns": self.impute_cols,
                "missing_indicators": len(self.impute_cols), "duplicate_columns_dropped": self.duplicates,
                "features": len(self.names),
                "property_levels": len(self.encoding["property_levels"]),
                "price_fence_low": self.encoding["price_low"], "price_fence_high": self.encoding["price_high"]}
