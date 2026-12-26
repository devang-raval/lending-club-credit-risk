"""
Training.

Per track (A/B) and model family (logreg, rf, xgb, lgbm):
    1. small random search, fit on train, scored on validation
       (boosting uses early stopping on validation AUC)
    2. drop-group ablation of the candidate feature groups, decided per family
    3. the chosen config is refit on train only -> validation predictions
       (these set the recalibration shift and the validation metrics)
    4. final: the same config refit on all of 2013-2014 (FeatureBuilder included)

No resampling and no class weights: the default rate (~13%) isn't extreme, AUC
doesn't need it, and reweighting would distort the probabilities we want to calibrate.

This module only computes. The notebook logs everything to MLflow afterwards
through tracking.log_run (retry-safe): one parent run per track x family with the
selected config, ablation table, plots and model, plus a child run per search trial.
"""
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from config import RANDOM_STATE
from features import CANDIDATE_GROUPS, FeatureBuilder

FAMILIES = ["logreg", "rf", "xgb", "lgbm"]
FAMILY_LABEL = {"logreg": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost", "lgbm": "LightGBM"}

MAX_ROUNDS = 3000          # boosting ceiling; early stopping picks the real number
ES_ROUNDS = 100            # stop after 100 rounds with no validation-AUC gain
RF_TREES = 300
ABLATION_TOL = 0.0005      # keep a candidate group only if dropping it costs > 0.0005 validation AUC

N_ITER = {"logreg": 6, "rf": 8, "xgb": 12, "lgbm": 12}
SEARCH_SPACE = {
    "logreg": {"C": [0.001, 0.003, 0.01, 0.03, 0.1, 1.0]},
    "rf": {
        "max_depth": [8, 12, 16],
        "min_samples_leaf": [100, 200, 400],
        "max_features": ["sqrt", 0.3, 0.5],
        "max_samples": [0.5, 0.8],
    },
    "xgb": {
        "learning_rate": [0.02, 0.05, 0.1],
        "max_depth": [3, 4, 5, 6],
        "min_child_weight": [1, 10, 50, 100],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "reg_lambda": [1, 5, 20],
    },
    "lgbm": {
        "learning_rate": [0.02, 0.05, 0.1],
        "num_leaves": [15, 31, 63],
        "min_child_samples": [100, 200, 400, 800],
        "subsample": [0.7, 0.85, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "reg_lambda": [0, 1, 5, 20],
    },
}


# estimators
def make_estimator(family: str, params: dict, n_estimators: int = None):
    """Unfitted estimator. Boosting without n_estimators -> early-stopping mode."""
    if family == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, **params))
    if family == "rf":
        return RandomForestClassifier(n_estimators=RF_TREES, n_jobs=-1, random_state=RANDOM_STATE, **params)
    if family == "xgb":
        es = {} if n_estimators else {"early_stopping_rounds": ES_ROUNDS}
        return XGBClassifier(n_estimators=n_estimators or MAX_ROUNDS, tree_method="hist", eval_metric="auc",
                             n_jobs=-1, random_state=RANDOM_STATE, **es, **params)
    if family == "lgbm":
        return LGBMClassifier(n_estimators=n_estimators or MAX_ROUNDS, metric="auc", subsample_freq=1,
                              n_jobs=-1, random_state=RANDOM_STATE, verbose=-1, **params)
    raise ValueError(family)


def fit_and_score(family, params, X_tr, y_tr, X_va, y_va):
    """Fit on train, predict validation. Returns (model, valid_pred, n_estimators_used)."""
    model = make_estimator(family, params)
    if family == "xgb":
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        n = model.best_iteration + 1
        pred = model.predict_proba(X_va, iteration_range=(0, n))[:, 1]
    elif family == "lgbm":
        model.fit(X_tr, y_tr, eval_X=(X_va,), eval_y=(y_va,),
                  callbacks=[early_stopping(ES_ROUNDS, verbose=False), log_evaluation(0)])
        n = model.best_iteration_
        pred = model.predict_proba(X_va, num_iteration=n)[:, 1]
    else:
        model.fit(X_tr, y_tr)
        n = RF_TREES if family == "rf" else None
        pred = model.predict_proba(X_va)[:, 1]
    return model, pred, n


# search + ablation
def random_search(family, X_tr, y_tr, X_va, y_va):
    """Small random search. Returns trials sorted by validation AUC.

    Computes only; the caller logs each trial as an MLflow child run afterwards
    (tracking.log_run), so a logging hiccup can't lose the work.
    """
    rows = []
    sampler = ParameterSampler(SEARCH_SPACE[family], n_iter=N_ITER[family], random_state=RANDOM_STATE)
    for i, params in enumerate(sampler):
        t0 = time.time()
        _, pred, n = fit_and_score(family, params, X_tr, y_tr, X_va, y_va)
        rows.append({"trial": i, **params, "n_estimators_used": n,
                     "valid_auc": roc_auc_score(y_va, pred), "fit_seconds": time.time() - t0})
    return pd.DataFrame(rows).sort_values("valid_auc", ascending=False).reset_index(drop=True)


def drop_group_ablation(family, params, fb, X_tr, y_tr, X_va, y_va, tol=ABLATION_TOL):
    """Drop each candidate group on its own; then drop every group that doesn't clearly help.

    A group "clearly helps" if removing it costs more than `tol` validation AUC.
    The combined drop is checked too (the groups overlap); if it costs more than
    `tol`, fall back to dropping only the single least useful group.
    """
    def score(drop):
        cols = fb.columns(drop_groups=drop)
        _, pred, _ = fit_and_score(family, params, X_tr[cols], y_tr, X_va[cols], y_va)
        return roc_auc_score(y_va, pred)

    full = score([])
    rows = [{"dropped": "(none)", "valid_auc": full, "delta_vs_full": 0.0}]
    for g in CANDIDATE_GROUPS:
        a = score([g])
        rows.append({"dropped": g, "valid_auc": a, "delta_vs_full": a - full})
    single = pd.DataFrame(rows).set_index("dropped")

    deltas = single.drop(index="(none)")["delta_vs_full"]
    to_drop = sorted(deltas[deltas >= -tol].index)
    if len(to_drop) > 1:
        a = score(to_drop)
        single.loc["+".join(to_drop)] = [a, a - full]
        if a < full - tol:
            to_drop = [deltas.idxmax()] if deltas.max() >= -tol else []
    return single, to_drop


# pipelines + recal
def make_pipeline_for(family, params, track, drop_groups, n_estimators):
    """Raw loan rows -> probability: FeatureBuilder + model with a fixed number of trees/rounds."""
    return Pipeline([
        ("features", FeatureBuilder(track=track, drop_groups=tuple(drop_groups))),
        ("model", make_estimator(family, params, n_estimators=n_estimators)),
    ])


def fit_intercept_shift(p, y) -> float:
    """Intercept-only recalibration: the logit shift d such that mean(sigmoid(logit(p) + d)) = mean(y).

    That's the maximum-likelihood intercept of a logistic regression of y on an
    offset of logit(p), i.e. it fixes calibration-in-the-large without touching ranking.
    """
    z = logit(np.clip(np.asarray(p), 1e-6, 1 - 1e-6))
    target = float(np.mean(y))
    return brentq(lambda d: expit(z + d).mean() - target, -5, 5)


def apply_shift(p, d: float):
    return expit(logit(np.clip(np.asarray(p), 1e-6, 1 - 1e-6)) + d)


class IntRateBenchmark:
    """The track A benchmark: logistic regression on int_rate alone."""

    def fit(self, df, y):
        self.model_ = LogisticRegression().fit(df[["int_rate"]].astype(float), y)
        return self

    def predict_proba(self, df):
        return self.model_.predict_proba(df[["int_rate"]].astype(float))
