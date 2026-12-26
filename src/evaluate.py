"""
Evaluation.

Ranking and calibration are judged separately:
    ranking:      ROC-AUC (bootstrap 95% CI), PR-AUC, KS
    calibration:  Brier, mean predicted vs actual, expected calibration error, reliability curve
Paired model comparisons use DeLong's test (fast, exact for correlated AUCs) plus a
paired bootstrap CI on the AUC difference (same resamples for both models).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm, rankdata
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve

from config import RANDOM_STATE


# metrics
def ks_stat(y, p) -> float:
    """Kolmogorov-Smirnov: max gap between the cumulative score distributions of defaulters and repayers."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def ece(y, p, n_bins: int = 10) -> float:
    """Expected calibration error over equal-count bins."""
    y, p = np.asarray(y), np.asarray(p)
    bins = np.array_split(np.argsort(p), n_bins)
    return float(sum(len(b) / len(p) * abs(p[b].mean() - y[b].mean()) for b in bins))


def metrics(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    return {
        "auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "ks": ks_stat(y, p),
        "brier": brier_score_loss(y, p),
        "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "mean_pred": float(p.mean()),
        "actual_rate": float(y.mean()),
        "ece": ece(y, p),
    }


def metrics_table(y, preds: dict) -> pd.DataFrame:
    return pd.DataFrame({name: metrics(y, p) for name, p in preds.items()}).T


# bootstrap AUC
def bootstrap_aucs(y, preds: dict, n_boot: int = 1000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """AUC of every model on the same n_boot resamples (rows = resamples, cols = models).

    Uses resample counts as weights over each model's sorted unique scores, so each
    resample costs a few bincounts instead of a full sort.
    """
    y = np.asarray(y).astype(float)
    rng = np.random.default_rng(seed)
    n = len(y)
    prep = {}
    for name, p in preds.items():
        u, inv = np.unique(np.asarray(p), return_inverse=True)
        prep[name] = (inv, len(u))
    out = {name: np.empty(n_boot) for name in preds}
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        wpos, wneg = w * y, w * (1 - y)
        for name, (inv, L) in prep.items():
            pos = np.bincount(inv, weights=wpos, minlength=L)
            neg = np.bincount(inv, weights=wneg, minlength=L)
            below = np.cumsum(neg) - neg
            out[name][b] = (pos * (below + 0.5 * neg)).sum() / (pos.sum() * neg.sum())
    return pd.DataFrame(out)


def auc_ci_table(y, preds: dict, boot: pd.DataFrame = None, **kw) -> pd.DataFrame:
    boot = bootstrap_aucs(y, preds, **kw) if boot is None else boot
    return pd.DataFrame({
        "auc": {k: roc_auc_score(y, p) for k, p in preds.items()},
        "ci_low": boot.quantile(0.025),
        "ci_high": boot.quantile(0.975),
    })


# DeLong
def _delong_cov(y, preds_2d):
    """Fast DeLong (Sun & Xu 2014): AUCs and their covariance for k models on the same rows."""
    y = np.asarray(y)
    pos, neg = preds_2d[:, y == 1], preds_2d[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.vstack([rankdata(r) for r in pos])
    ty = np.vstack([rankdata(r) for r in neg])
    tz = np.vstack([rankdata(r) for r in np.hstack([pos, neg])])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def delong_test(y, p1, p2) -> dict:
    aucs, cov = _delong_cov(y, np.vstack([np.asarray(p1), np.asarray(p2)]))
    diff = aucs[0] - aucs[1]
    se = np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    z = diff / se
    return {"auc_1": aucs[0], "auc_2": aucs[1], "diff": diff, "se": se, "z": z, "p_value": 2 * norm.sf(abs(z))}


def paired_comparisons(y, preds: dict, pairs: list, boot: pd.DataFrame = None, **kw) -> pd.DataFrame:
    """For each (a, b) pair: AUC_a - AUC_b with DeLong p-value and paired-bootstrap 95% CI."""
    boot = bootstrap_aucs(y, preds, **kw) if boot is None else boot
    rows = []
    for a, b in pairs:
        d = delong_test(y, preds[a], preds[b])
        diff_boot = boot[a] - boot[b]
        rows.append({"model": a, "vs": b, "auc_model": d["auc_1"], "auc_vs": d["auc_2"],
                     "diff": d["diff"], "boot_ci_low": diff_boot.quantile(0.025),
                     "boot_ci_high": diff_boot.quantile(0.975), "delong_z": d["z"], "delong_p": d["p_value"]})
    return pd.DataFrame(rows)


# calibration
def calibration_table(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Equal-count bins of predicted probability: mean predicted vs observed default rate."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False)
    return df.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), actual=("y", "mean"))


def plot_calibration(y, preds: dict, title: str = "", ax=None, n_bins: int = 10):
    """Reliability diagram: one line per model, 45-degree line = perfect calibration."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 5))
    hi = 0
    for name, p in preds.items():
        t = calibration_table(y, p, n_bins)
        ax.plot(t["mean_pred"], t["actual"], marker="o", ms=4, label=f"{name} (mean {np.mean(p):.1%})")
        hi = max(hi, t["mean_pred"].max(), t["actual"].max())
    hi = min(1.0, hi * 1.08)
    ax.plot([0, hi], [0, hi], ls="--", color="grey", lw=1)
    ax.set_xlim(0, hi); ax.set_ylim(0, hi)
    ax.set_xlabel("Mean predicted default rate (decile)")
    ax.set_ylabel("Observed default rate")
    ax.set_title(f"{title}\nactual rate {np.mean(y):.1%}")
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1))
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1))
    ax.legend(fontsize=8)
    return ax


def plot_roc(y, preds: dict, title: str = "", ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 5))
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, lw=1.3, label=f"{name} ({roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=1)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(title); ax.legend(fontsize=8)
    return ax
