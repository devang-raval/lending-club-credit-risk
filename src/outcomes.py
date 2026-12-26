"""
Realised loan outcomes for the modelling population.

Reads the payment and recovery columns from the raw Lending Club file for the loans
in our population (individual 36-month loans, closed, 2013-2015) and writes
data/processed/loan_outcomes.parquet, keyed by `id`.

These are post-origination columns (LEAKAGE_COLS). They stay physically separate
from loans.parquet and are joined on `id` only inside the business analysis (notebook 05).
Nothing here may ever feed features.py.

Also checks what `total_pymnt` is made of before anyone uses it.

Usage (from the project root, venv active):
    python src/outcomes.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ID_COL, OUTCOME_COLS, OUTCOMES_PARQUET, RAW_DIR, TARGET  # noqa: E402
from features import INPUT_COLS  # noqa: E402
from ingest import find_raw_file  # noqa: E402
from population import load_population  # noqa: E402

assert not set(OUTCOME_COLS) & set(INPUT_COLS), "outcome columns must never be model inputs"

# LC's investor service fee: 1% of each borrower payment. Only used
# here to size its effect; business.py deducts it.
LC_SERVICE_FEE = 0.01

PAYMENT_PARTS = ["total_rec_prncp", "total_rec_int", "total_rec_late_fee", "recoveries"]


def read_outcomes(ids: pd.Index) -> pd.DataFrame:
    raw = find_raw_file(RAW_DIR)
    df = pd.read_csv(raw, usecols=[ID_COL] + OUTCOME_COLS, low_memory=False)
    df[ID_COL] = pd.to_numeric(df[ID_COL], errors="coerce").astype("Int64")
    df = df[df[ID_COL].isin(ids)].copy()
    for c in OUTCOME_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df.reset_index(drop=True)


def check_total_pymnt(df: pd.DataFrame) -> pd.DataFrame:
    """Which identity does total_pymnt satisfy? Share of loans within 1 cent... 5 dollars."""
    parts = df[PAYMENT_PARTS].sum(axis=1)
    cands = {
        "prncp + int + late_fee + recoveries": parts,
        "prncp + int + late_fee + recoveries - collection_fee": parts - df["collection_recovery_fee"],
        "prncp + int + late_fee": df[["total_rec_prncp", "total_rec_int", "total_rec_late_fee"]].sum(axis=1),
    }
    rows = []
    for name, v in cands.items():
        d = (df["total_pymnt"] - v).abs()
        rows.append({"identity": name, "within_1c": (d <= 0.01).mean(), "within_1usd": (d <= 1).mean(),
                     "max_abs_diff": d.max()})
    return pd.DataFrame(rows).set_index("identity")


def main() -> None:
    t0 = time.time()
    pop = load_population(include_test=True)[[ID_COL, "split", TARGET, "loan_amnt"]]
    out = read_outcomes(pd.Index(pop[ID_COL]))
    assert out[ID_COL].is_unique and len(out) == len(pop), (len(out), len(pop))
    assert out[OUTCOME_COLS].notna().all().all(), out[OUTCOME_COLS].isna().sum()

    m = pop.merge(out, on=ID_COL)
    print(f"{len(out):,} loans with outcomes ({time.time() - t0:.0f}s)\n")
    print("What total_pymnt is made of:")
    print(check_total_pymnt(m).to_string(float_format=lambda x: f"{x:,.4f}"), "\n")

    paid, dflt = m[m[TARGET] == 0], m[m[TARGET] == 1]
    print(f"funded_amnt < loan_amnt on {(m['funded_amnt'] < m['loan_amnt']).mean():.2%} of loans")
    print(f"fully paid: principal repaid in full on {np.isclose(paid['total_rec_prncp'], paid['funded_amnt'], atol=1).mean():.2%}")
    print(f"defaulted:  any recovery on {(dflt['recoveries'] > 0).mean():.1%}; "
          f"collection fee / recoveries = {dflt['collection_recovery_fee'].sum() / dflt['recoveries'].sum():.1%}")
    fee = LC_SERVICE_FEE * m[["total_rec_prncp", "total_rec_int", "total_rec_late_fee"]].sum(axis=1).sum()
    print(f"LC's 1% service fee costs {fee / m['funded_amnt'].sum():.2%} of funded dollars")

    OUTCOMES_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUTCOMES_PARQUET, index=False)
    print(f"\nSaved {OUTCOMES_PARQUET.name}: {out.shape[0]:,} rows x {out.shape[1]} cols")


if __name__ == "__main__":
    main()
