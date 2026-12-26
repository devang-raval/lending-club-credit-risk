"""
The one-off local step before the Databricks medallion job runs.

1. Reference profiles from the local files: what each Databricks layer must reproduce.
     raw:           data rows, footer rows and header of the raw CSV (bronze checks)
     loans:         rows, closed, default rate, per-column nulls, numeric sums, distinct counts,
                    status counts of loans.parquet (silver parity check)
     population:    modelling population per split (gold check)
     model_outputs: row counts of the model and strategy parquet files (gold check)
2. Unity Catalog schemas and volumes, created if missing.
3. Uploads: the raw .csv.gz (not the 1.6 GB CSV), the model and strategy parquet files and the profiles.

Usage (project root, venv active, signed in to Databricks):
    python src/upload_to_databricks.py                  # everything
    python src/upload_to_databricks.py --profiles-only  # just rebuild data/processed/parity/reference.json
    python src/upload_to_databricks.py --skip-raw       # don't re-send the 374 MB file
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from ingest import find_raw_file  # noqa: E402
from population import load_population  # noqa: E402

REFERENCE_JSON = C.PARITY_DIR / "reference.json"


# profiles
def raw_profile() -> dict:
    gz = C.RAW_DIR / C.RAW_GZ_NAME
    header = list(pd.read_csv(gz, nrows=0).columns)
    r = pd.read_csv(find_raw_file(C.RAW_DIR), usecols=["loan_status"], low_memory=False)
    return {"columns": header, "data_rows": len(r), "footer_rows": int(r["loan_status"].isna().sum())}


def loans_profile() -> dict:
    df = pd.read_parquet(C.LOANS_PARQUET)
    numeric = sorted(c for c, t in df.dtypes.items() if str(t) == "float64")
    assert numeric == sorted(C.ORIGINATION_NUMERIC_COLS), "ORIGINATION_NUMERIC_COLS is out of date"
    text = [c for c, t in df.dtypes.items() if str(t) in ("string", "str", "object")]
    closed = df[C.TARGET].notna()
    return {
        "rows": len(df), "closed": int(closed.sum()), "defaults": int(df.loc[closed, C.TARGET].sum()),
        "default_rate": float(df.loc[closed, C.TARGET].mean()), "distinct_id": int(df[C.ID_COL].nunique()),
        "min_issue_d": str(df["issue_d"].min().date()), "max_issue_d": str(df["issue_d"].max().date()),
        "null_counts": {c: int(df[c].isna().sum()) for c in df.columns},
        "sums": {c: float(df[c].sum()) for c in C.ORIGINATION_NUMERIC_COLS},
        "nunique": {c: int(df[c].nunique()) for c in text},
        "status_counts": {k: int(v) for k, v in df["loan_status"].value_counts().items()},
    }


def build_reference() -> dict:
    t0 = time.time()
    pop = load_population(include_test=True)
    ref = {"raw": raw_profile(), "loans": loans_profile(),
           "population": {k: int(v) for k, v in pop["split"].value_counts().items()},
           "model_outputs": {name: pq.read_metadata(path).num_rows for name, path in C.MODEL_OUTPUT_FILES.items()}}
    C.PARITY_DIR.mkdir(parents=True, exist_ok=True)
    REFERENCE_JSON.write_text(json.dumps(ref, indent=1))
    print(f"reference profiles -> {REFERENCE_JSON.relative_to(C.ROOT)} ({time.time() - t0:.0f}s): "
          f"raw {ref['raw']['data_rows']:,} rows ({ref['raw']['footer_rows']} footers), "
          f"loans {ref['loans']['rows']:,}, population {ref['population']}")
    return ref


# Unity Catalog
def ensure_uc(w) -> None:
    from databricks.sdk.errors import NotFound
    from databricks.sdk.service.catalog import VolumeType
    for schema in (C.UC_SCHEMA_OPS, C.UC_SCHEMA_BRONZE, C.UC_SCHEMA_SILVER, C.UC_SCHEMA_GOLD):
        try:
            w.schemas.get(f"{C.UC_CATALOG}.{schema}")
        except NotFound:
            w.schemas.create(name=schema, catalog_name=C.UC_CATALOG, comment="Lending Club credit-risk project")
            print(f"created schema {C.UC_CATALOG}.{schema}")
    for vol in (C.UC_VOLUME_RAW, C.UC_VOLUME_MODEL):
        try:
            w.volumes.read(f"{C.UC_CATALOG}.{C.UC_SCHEMA_OPS}.{vol}")
        except NotFound:
            w.volumes.create(catalog_name=C.UC_CATALOG, schema_name=C.UC_SCHEMA_OPS, name=vol,
                             volume_type=VolumeType.MANAGED)
            print(f"created volume {C.UC_CATALOG}.{C.UC_SCHEMA_OPS}.{vol}")


def volume_path(volume: str, name: str) -> str:
    return f"/Volumes/{C.UC_CATALOG}/{C.UC_SCHEMA_OPS}/{volume}/{name}"


def upload(w, local: Path, remote: str, skip_if_same_size: bool = False) -> None:
    size = local.stat().st_size
    if skip_if_same_size:
        try:
            if w.files.get_metadata(remote).content_length == size:
                print(f"  = {remote} already there ({size / 1e6:,.0f} MB), skipped")
                return
        except Exception:  # noqa: BLE001 - not there yet
            pass
    t0 = time.time()
    with open(local, "rb") as f:
        w.files.upload(remote, f, overwrite=True)
    print(f"  -> {remote} ({size / 1e6:,.1f} MB, {time.time() - t0:.0f}s)")


def spark_friendly_parquet(src: Path, dst: Path) -> None:
    """Spark can't read nanosecond timestamps; rewrite any timestamp column at microsecond precision."""
    t = pq.read_table(src)
    fields = [pa.field(f.name, pa.timestamp("us")) if pa.types.is_timestamp(f.type) else f for f in t.schema]
    pq.write_table(t.cast(pa.schema(fields)), dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles-only", action="store_true")
    ap.add_argument("--skip-raw", action="store_true")
    args = ap.parse_args()

    build_reference()
    if args.profiles_only:
        return

    from dbx import workspace_client
    w = workspace_client()
    ensure_uc(w)
    if not args.skip_raw:
        upload(w, C.RAW_DIR / C.RAW_GZ_NAME, volume_path(C.UC_VOLUME_RAW, C.RAW_GZ_NAME), skip_if_same_size=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name, path in C.MODEL_OUTPUT_FILES.items():
            out = Path(tmp) / f"{name}.parquet"
            spark_friendly_parquet(path, out)
            upload(w, out, volume_path(C.UC_VOLUME_MODEL, f"{name}.parquet"))
    upload(w, REFERENCE_JSON, volume_path(C.UC_VOLUME_MODEL, "reference/reference.json"))
    print("done")


if __name__ == "__main__":
    main()
