"""
Feature engineering.

FeatureBuilder turns the modelling population (population.load_population) into a
model-ready, all-numeric matrix with no missing values. Everything learned from
data (caps, medians, purpose levels, which columns get a missing flag) is learned
in fit(), so:
    - while tuning:      fit on train (2013 - Jun 2014), transform train + valid
    - for the final run: fit on all of 2013-2014, transform 2015

Scaling is left to the model pipelines (the logistic regression needs it, trees don't).

    from population import load_population
    from features import FeatureBuilder

    pop = load_population()
    train, valid = pop[pop.split == "train"], pop[pop.split == "valid"]
    fb = FeatureBuilder(track="A").fit(train)
    X_tr, X_va = fb.transform(train), fb.transform(valid)
    cols = fb.columns(drop_groups=["cand_open_acc"])   # for the ablation
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from config import DATE_COL, LEAKAGE_COLS, ORIGINATION_COLS, TRACK_EXCLUDE

# Raw columns the builder reads. Anything else in the input frame is ignored,
# so a stray column can't sneak into the model.
INPUT_COLS = [
    "int_rate", "loan_amnt", "annual_inc", "dti", "fico_range_low", "fico_range_high",
    DATE_COL, "earliest_cr_line", "emp_length", "home_ownership", "purpose",
    "avg_cur_bal", "total_rev_hi_lim", "revol_bal", "mort_acc", "revol_util",
    "percent_bc_gt_75", "num_actv_rev_tl", "acc_open_past_24mths", "inq_last_6mths",
    "open_acc", "total_acc",
]
assert set(INPUT_COLS) <= set(ORIGINATION_COLS), "builder may only read origination-time columns"
assert not set(INPUT_COLS) & set(LEAKAGE_COLS), "builder reads a leakage column"

# Feature groups, in output order. The purpose dummies are filled in by fit().
# cand_* groups are kept as candidates for the drop-group ablation.
BASE_GROUPS = {
    "pricing":        ["int_rate"],                       # track A only
    "credit_quality": ["fico_mid", "credit_hist_yrs"],
    "capacity":       ["loan_to_income", "dti", "log_avg_cur_bal", "log_total_rev_hi_lim", "mort_acc"],
    "utilisation":    ["revol_util", "percent_bc_gt_75", "num_actv_rev_tl"],
    "credit_seeking": ["acc_open_past_24mths", "inq_last_6mths"],
    "employment":     ["emp_missing", "emp_10plus"],
    "home":           ["home_RENT", "home_OWN_OTHER"],    # reference level: MORTGAGE
    "purpose":        [],                                  # purpose_<level>; reference: debt_consolidation
    "cand_revol_bal": ["log_revol_bal"],
    "cand_open_acc":  ["open_acc"],
    "cand_total_acc": ["total_acc"],
    "cand_log_income": ["log_annual_inc"],
}
CANDIDATE_GROUPS = [g for g in BASE_GROUPS if g.startswith("cand_")]

# Continuous columns get winsorised at the fit data's 99.5th percentile, except
# where the EDA gave a natural cap or the column is bounded anyway.
LOG_COLS = ["avg_cur_bal", "total_rev_hi_lim", "revol_bal", "annual_inc"]
FIXED_CAPS = {
    "inq_last_6mths": 3,    # default risk flattens after ~2-3 inquiries
    "revol_util": 110,      # >100% (over limit) is real and risky; the 892% tail isn't
}
NO_CAP = {"fico_mid", "int_rate", "percent_bc_gt_75"}   # naturally bounded; capping only blurs the ends
WINSOR_Q = 0.995
NONNEG = ["dti", "revol_util", "credit_hist_yrs", "loan_to_income"]   # floor at 0

PURPOSE_REF = "debt_consolidation"
PURPOSE_RARE_SHARE = 0.005   # levels under 0.5% of the fit data -> "other"
MISSING_FLAG_SHARE = 0.005   # add a <col>_missing flag if >= 0.5% missing in the fit data


def _raw_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise derivations that don't need anything learned from data."""
    f = pd.DataFrame(index=df.index)
    f["int_rate"] = df["int_rate"]
    f["fico_mid"] = (df["fico_range_low"] + df["fico_range_high"]) / 2
    f["credit_hist_yrs"] = (df[DATE_COL] - df["earliest_cr_line"]).dt.days / 365.25
    income = df["annual_inc"].where(df["annual_inc"] > 0)          # $0 income -> unknown
    f["loan_to_income"] = df["loan_amnt"] / income
    f["dti"] = df["dti"]
    for c in ["avg_cur_bal", "total_rev_hi_lim", "revol_bal"]:
        f[c] = df[c]
    f["annual_inc"] = income
    for c in ["mort_acc", "revol_util", "percent_bc_gt_75", "num_actv_rev_tl",
              "acc_open_past_24mths", "inq_last_6mths", "open_acc", "total_acc"]:
        f[c] = df[c]
    f = f.astype(float)

    # emp_length: notebook 02 showed the signal is only "missing" and "10+ years"
    f["emp_missing"] = df["emp_length"].isna().astype(float)
    f["emp_10plus"] = (df["emp_length"] == "10+ years").fillna(False).astype(float)

    home = df["home_ownership"].fillna("OTHER")
    f["home_RENT"] = (home == "RENT").astype(float)
    f["home_OWN_OTHER"] = (~home.isin(["RENT", "MORTGAGE"])).astype(float)
    return f


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Fit on the training window, then transform any split. track = "A" or "B".

    drop_groups leaves whole feature groups out of the output (the ablation in notebook 04
    decides which candidate groups to drop), so a fitted builder + model can be
    saved as one pipeline that goes straight from raw loan rows to a probability.
    """

    def __init__(self, track: str = "A", drop_groups: tuple = ()):
        self.track = track
        self.drop_groups = drop_groups

    # fit
    def fit(self, df: pd.DataFrame, y=None):
        if self.track not in TRACK_EXCLUDE:
            raise ValueError(f"track must be one of {list(TRACK_EXCLUDE)}")
        raw = _raw_features(df)

        # Caps: fixed where we chose one, else the 99.5th percentile of the fit data
        cont = [c for c in raw.columns if raw[c].nunique() > 2 and c not in NO_CAP]
        self.caps_ = {c: FIXED_CAPS.get(c, float(raw[c].quantile(WINSOR_Q))) for c in cont}

        # Purpose levels: keep the common ones, fold the rest into "other"
        share = df["purpose"].value_counts(normalize=True)
        self.purpose_levels_ = sorted(
            lvl for lvl in share[share >= PURPOSE_RARE_SHARE].index
            if lvl not in (PURPOSE_REF, "other"))

        shaped = self._shape(raw)
        self.missing_flags_ = [c for c in shaped.columns
                               if shaped[c].isna().mean() >= MISSING_FLAG_SHARE]
        self.medians_ = shaped.median()

        # Final group -> column map for this track
        groups = {g: list(cols) for g, cols in BASE_GROUPS.items()}
        groups["purpose"] = [f"purpose_{lvl}" for lvl in self.purpose_levels_] + ["purpose_other"]
        if "int_rate" in TRACK_EXCLUDE[self.track]:
            groups.pop("pricing")
        for g, cols in groups.items():          # a missing flag travels with its feature
            cols += [f"{c}_missing" for c in cols if c in self.missing_flags_]
        unknown = set(self.drop_groups) - set(groups)
        if unknown:
            raise KeyError(f"unknown groups in drop_groups: {sorted(unknown)}")
        self.groups_ = groups
        self.feature_names_ = self.columns(drop_groups=self.drop_groups)
        return self

    # transform
    def _shape(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Cap, floor, log. Missing values stay missing here."""
        s = raw.copy()
        for c, cap in self.caps_.items():
            s[c] = s[c].clip(upper=cap)
        for c in NONNEG:
            s[c] = s[c].clip(lower=0)
        for c in LOG_COLS:
            s[f"log_{c}"] = np.log1p(s.pop(c).clip(lower=0))
        return s

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        shaped = self._shape(_raw_features(df))
        for c in self.missing_flags_:
            shaped[f"{c}_missing"] = shaped[c].isna().astype(float)
        shaped = shaped.fillna(self.medians_)

        purpose = df["purpose"].where(df["purpose"].isin(self.purpose_levels_ + [PURPOSE_REF]), "other")
        for lvl in self.purpose_levels_ + ["other"]:
            shaped[f"purpose_{lvl}"] = (purpose == lvl).astype(float)

        X = shaped[self.feature_names_]
        if X.isna().any().any() or not np.isfinite(X.to_numpy()).all():
            raise ValueError("FeatureBuilder produced NaN/inf; check the input columns")
        return X

    # helpers
    def columns(self, drop_groups=()) -> list:
        """Feature columns with some groups left out (for the drop-group ablation)."""
        unknown = set(drop_groups) - set(self.groups_)
        if unknown:
            raise KeyError(f"unknown groups: {sorted(unknown)}")
        return [c for g, cols in self.groups_.items() if g not in drop_groups for c in cols]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_)
