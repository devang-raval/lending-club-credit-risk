"""
Data sourcing / ingestion.

Reads the raw Lending Club accepted-loans file from data/raw, keeps only
origination-time columns, builds the binary default target and saves
data/processed/loans.parquet.

The output keeps ALL loans (including still-open ones, target = NA) so the
Power BI layer can show the full book. Modelling filters to closed loans.

Usage (from the project root, venv active):
    python src/ingest.py              # full file, takes a few minutes
    python src/ingest.py --nrows 200000   # quick sample for testing
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (  # noqa: E402
    CLOSED_STATUS_MAP, DATE_COLS_RAW, ID_COL, LOANS_PARQUET,
    ORIGINATION_COLS, PROCESSED_DIR, RAW_DIR, RAW_FILE_PATTERN, TARGET,
)


def find_raw_file(raw_dir: Path) -> Path:
    """Locate the accepted-loans file wherever the Kaggle unzip put it.
    Prefers the plain .csv over .csv.gz because it reads faster."""
    candidates = [p for p in raw_dir.rglob(RAW_FILE_PATTERN)
                  if p.is_file() and p.suffix in (".csv", ".gz")]
    if not candidates:
        raise FileNotFoundError(
            f"No file matching '{RAW_FILE_PATTERN}' under {raw_dir}.\n"
            "Run setup.ps1 (Kaggle download) or drop the file in data/raw/."
        )
    candidates.sort(key=lambda p: (p.suffix != ".csv", len(str(p))))
    return candidates[0]


def load_raw(path: Path, nrows: int | None = None) -> pd.DataFrame:
    wanted = set(ORIGINATION_COLS)
    df = pd.read_csv(path, usecols=lambda c: c in wanted,
                     low_memory=False, nrows=nrows)
    missing = wanted - set(df.columns)
    if missing:
        print(f"  ! columns not found in raw file (skipped): {sorted(missing)}")
    return df


def clean_types(df: pd.DataFrame) -> pd.DataFrame:
    # The raw file has summary/footer rows with text in `id` and nothing else.
    df = df[df["loan_status"].notna()].copy()
    df[ID_COL] = pd.to_numeric(df[ID_COL], errors="coerce").astype("Int64")

    for col in DATE_COLS_RAW:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], format="%b-%Y", errors="coerce")

    # Plain strings -> pandas string dtype (keeps parquet happy with NaNs).
    text_cols = [c for c in df.columns if pd.api.types.is_string_dtype(df[c].dtype)]
    for col in text_cols:
        df[col] = df[col].astype("string").str.strip()
    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    df[TARGET] = df["loan_status"].map(CLOSED_STATUS_MAP).astype("Int8")
    return df


def summarise(df: pd.DataFrame) -> None:
    closed = df[df[TARGET].notna()]
    print(f"\n  rows (all loans):     {len(df):,}")
    print(f"  rows (closed loans):  {len(closed):,}  "
          f"({len(closed) / len(df):.1%} of book)")
    print(f"  default rate (closed): {closed[TARGET].mean():.2%}")
    print(f"  issue dates:          {df['issue_d'].min():%b %Y} -> "
          f"{df['issue_d'].max():%b %Y}")
    print(f"  columns:              {df.shape[1]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--nrows", type=int, default=None,
                        help="read only the first N rows (for quick tests)")
    args = parser.parse_args()

    t0 = time.time()
    raw_path = find_raw_file(RAW_DIR)
    print(f"Reading {raw_path.relative_to(RAW_DIR.parent.parent)} ...")
    df = load_raw(raw_path, nrows=args.nrows)
    df = clean_types(df)
    df = add_target(df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(LOANS_PARQUET, index=False)
    summarise(df)
    print(f"\nSaved {LOANS_PARQUET.relative_to(PROCESSED_DIR.parent.parent)} "
          f"in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
