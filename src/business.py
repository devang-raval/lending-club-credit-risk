"""
Investor loan selection: realised outcomes, expected loss, strategies.

Framing: an investor on LC's marketplace picks which listed 36-month loans to fund.
This is NOT an approval model: every loan here was already approved by LC, and
we never see rejected applicants, so there's no reject inference.

Money conventions (whole-loan view, per loan):
    received       = total_pymnt - collection_recovery_fee
                     (total_pymnt = principal + interest + late fees + GROSS recoveries;
                      checked in outcomes.py, exact to the cent)
    realised_ret   = received / funded_amnt - 1      (over the loan's life, not annualised)
    profit         = received - funded_amnt
    EAD            = funded_amnt - total_rec_prncp   (principal outstanding at charge-off)
    LGD            = 1 - (recoveries - collection_recovery_fee) / EAD

LC charges investors a 1% service fee on borrower payments. Results lead with the
net-of-fee figures (`profit_net_fee`, `return_net_fee`), with gross alongside.

Expected return of a new loan, from PD and LC's coupon r. The parameters are fitted
on validation-period outcomes only:
    yield(r)  = (1 - PD) * I_paid(r) + PD * I_def(r)   interest earned per $ funded
    EL rate   = PD * LGD * EAD_frac(r)                principal lost per $ funded
    E[ret]    = yield - EL rate
"""
import numpy as np
import pandas as pd

from config import TARGET

SERVICE_FEE = 0.01


# realised
def add_realised(df: pd.DataFrame) -> pd.DataFrame:
    """Per-loan realised money columns. Needs the outcome columns joined on id."""
    df = df.copy()
    df["received"] = df["total_pymnt"] - df["collection_recovery_fee"]
    df["profit"] = df["received"] - df["funded_amnt"]
    df["realised_ret"] = df["profit"] / df["funded_amnt"]
    df["profit_net_fee"] = df["profit"] - SERVICE_FEE * (
        df["total_rec_prncp"] + df["total_rec_int"] + df["total_rec_late_fee"])
    dflt = df[TARGET] == 1
    df["ead"] = np.where(dflt, df["funded_amnt"] - df["total_rec_prncp"], 0.0)
    net_rec = df["recoveries"] - df["collection_recovery_fee"]
    df["lgd"] = np.where(dflt, (1 - net_rec / df["ead"].where(df["ead"] > 0)).clip(0, 1), np.nan)
    df["realised_loss"] = np.where(dflt, df["ead"] - net_rec, 0.0)     # principal lost, $
    df["interest_frac"] = (df["total_rec_int"] + df["total_rec_late_fee"]) / df["funded_amnt"]
    return df


# expected loss
def fit_loss_params(valid: pd.DataFrame) -> dict:
    """LGD, EAD fraction and interest income as functions of the coupon, from validation outcomes."""
    paid, dflt = valid[valid[TARGET] == 0], valid[valid[TARGET] == 1]
    return {
        "lgd": float(np.average(dflt["lgd"], weights=dflt["ead"])),          # flat across segments
        "ead_frac": np.polyfit(dflt["int_rate"], dflt["ead"] / dflt["funded_amnt"], 1),
        "i_def": np.polyfit(dflt["int_rate"], dflt["interest_frac"], 1),
        "i_paid": np.polyfit(paid["int_rate"], paid["interest_frac"], 1),
    }


def expected_return(pd_: np.ndarray, int_rate: np.ndarray, prm: dict) -> pd.DataFrame:
    pd_, r = np.asarray(pd_, float), np.asarray(int_rate, float)
    ead_frac = np.clip(np.polyval(prm["ead_frac"], r), 0, 1)
    yld = (1 - pd_) * np.polyval(prm["i_paid"], r) + pd_ * np.polyval(prm["i_def"], r)
    el_rate = pd_ * prm["lgd"] * ead_frac
    return pd.DataFrame({"ead_frac": ead_frac, "yield": yld, "el_rate": el_rate, "exp_ret": yld - el_rate})


# strategies
def top_share(score: np.ndarray, share: float, higher_is_better: bool, seed: int = 42) -> np.ndarray:
    """Boolean mask of the best `share` of loans by score (ties broken at random, reproducibly)."""
    s = np.asarray(score, float) * (1 if higher_is_better else -1)
    jitter = np.random.default_rng(seed).random(len(s))
    order = np.lexsort((jitter, -s))                     # best first; jitter breaks ties
    mask = np.zeros(len(s), bool)
    mask[order[: int(round(share * len(s)))]] = True
    return mask


def portfolio(df: pd.DataFrame, mask: np.ndarray, el_cols=()) -> dict:
    f = df[mask]
    out = {
        "n_funded": int(mask.sum()),
        "share_loans": mask.mean(),
        "share_dollars": f["funded_amnt"].sum() / df["funded_amnt"].sum(),
        "funded_usd": f["funded_amnt"].sum(),
        "default_rate": f[TARGET].mean(),
        "return_net_fee": f["profit_net_fee"].sum() / f["funded_amnt"].sum(),   # lead with this one
        "profit_net_fee_usd": f["profit_net_fee"].sum(),
        "realised_return": f["profit"].sum() / f["funded_amnt"].sum(),          # gross of LC's 1% fee
        "profit_usd": f["profit"].sum(),
        "realised_loss_usd": f["realised_loss"].sum(),
    }
    for c in el_cols:                                    # e.g. expected-loss $ columns
        out[c] = f[c].sum()
    return out


def bootstrap_diff(df: pd.DataFrame, mask_a, mask_b, n_boot=1000, seed=42, chunk=100, profit_col="profit"):
    """Poisson bootstrap of (A - B) in $ profit and in return, same resamples for both."""
    rng = np.random.default_rng(seed)
    union = mask_a | mask_b
    p, f = df[profit_col].to_numpy()[union], df["funded_amnt"].to_numpy()[union]
    a, b = mask_a[union], mask_b[union]
    d_usd, d_ret = [], []
    for start in range(0, n_boot, chunk):
        w = rng.poisson(1.0, size=(min(chunk, n_boot - start), len(p))).astype(np.float32)
        pa, pb = w[:, a] @ p[a], w[:, b] @ p[b]
        fa, fb = w[:, a] @ f[a], w[:, b] @ f[b]
        d_usd.append(pa - pb)
        d_ret.append(pa / fa - pb / fb)
    d_usd, d_ret = np.concatenate(d_usd), np.concatenate(d_ret)
    return {"usd_ci": np.percentile(d_usd, [2.5, 97.5]), "ret_ci": np.percentile(d_ret, [2.5, 97.5])}
