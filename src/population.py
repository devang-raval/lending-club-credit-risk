"""
Modelling population: individual 36-month loans issued 2013-2015 that have closed,
tagged with a time-based `split` column (train / valid / test).

Definitions live in config.py so notebooks and scripts can't drift apart.

    from population import load_population
    pop = load_population()                      # train + valid only (default)
    pop = load_population(include_test=True)     # only for the final comparison
"""
import pandas as pd

from config import (
    DATE_COL, DROP_ALWAYS, LOANS_PARQUET, MODEL_APPLICATION_TYPE, MODEL_ISSUE_START,
    MODEL_TERM, TARGET, TEST_END, TRAIN_END, VALID_END,
)

SPLITS = ["train", "valid", "test"]


def assign_split(issue_d: pd.Series) -> pd.Series:
    split = pd.Series(pd.NA, index=issue_d.index, dtype="string")
    split[issue_d.between(MODEL_ISSUE_START, TRAIN_END)] = "train"
    split[(issue_d > TRAIN_END) & (issue_d <= VALID_END)] = "valid"
    split[(issue_d > VALID_END) & (issue_d <= TEST_END)] = "test"
    return split


def load_population(include_test: bool = False, path=LOANS_PARQUET) -> pd.DataFrame:
    """Closed individual 36-month loans, 2013-2015, with `split` added and DROP_ALWAYS removed.

    The test year is left out unless asked for, so it can't leak into
    analysis or feature selection by accident.
    """
    df = pd.read_parquet(path)
    df = df[(df["term"] == MODEL_TERM)
            & (df["application_type"] == MODEL_APPLICATION_TYPE)
            & df[TARGET].notna()].copy()
    df["split"] = assign_split(df[DATE_COL])
    df = df[df["split"].notna()]
    if not include_test:
        df = df[df["split"] != "test"]
    df[TARGET] = df[TARGET].astype(int)
    return df.drop(columns=[c for c in DROP_ALWAYS if c in df.columns]).reset_index(drop=True)
