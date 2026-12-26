"""
Shared pieces for the medallion tasks (bronze -> silver -> gold).

The tasks run as a Databricks Asset Bundle job on serverless compute. Each task
script puts <bundle root>/src and <bundle root>/pipeline on sys.path, so names,
column lists and the status map come from src/config.py, the same source the
local pipeline uses.
"""
import json
from datetime import datetime, timezone

from pyspark.sql import SparkSession

import config as C

spark = SparkSession.builder.getOrCreate()


def fq(schema: str, table: str) -> str:
    return f"{C.UC_CATALOG}.{schema}.{table}"


BRONZE_LOANS = fq(C.UC_SCHEMA_BRONZE, "loans_raw")
SILVER_LOANS = fq(C.UC_SCHEMA_SILVER, "loans")
SILVER_OUTCOMES = fq(C.UC_SCHEMA_SILVER, "loan_outcomes")
DQ_TABLE = fq(C.UC_SCHEMA_OPS, "dq_results")
PARITY_TABLE = fq(C.UC_SCHEMA_OPS, "parity_silver_vs_local")


def gold(table: str) -> str:
    return fq(C.UC_SCHEMA_GOLD, table)


RAW_PATH = f"/Volumes/{C.UC_CATALOG}/{C.UC_SCHEMA_OPS}/{C.UC_VOLUME_RAW}/{C.RAW_GZ_NAME}"
MODEL_DIR = f"/Volumes/{C.UC_CATALOG}/{C.UC_SCHEMA_OPS}/{C.UC_VOLUME_MODEL}"
REFERENCE_PATH = f"{MODEL_DIR}/reference/reference.json"


def reference() -> dict:
    """Profiles computed locally by src/upload_to_databricks.py (what each layer must reproduce)."""
    with open(REFERENCE_PATH) as f:
        return json.load(f)


def comment(table: str, text: str) -> None:
    spark.sql(f"COMMENT ON TABLE {table} IS '{text.replace(chr(39), '')}'")


class Checks:
    """Simple expectations. Every result is appended to ops.dq_results; any failure fails the task."""

    def __init__(self, layer: str):
        self.layer, self.rows = layer, []
        self.run_at = datetime.now(timezone.utc).replace(tzinfo=None)

    def expect(self, check: str, passed, detail: str = "") -> bool:
        passed = bool(passed)
        self.rows.append((self.run_at, self.layer, check, passed, str(detail)))
        print(f"[{'PASS' if passed else 'FAIL'}] {self.layer}: {check}  {detail}")
        return passed

    def finish(self) -> None:
        (spark.createDataFrame(self.rows, "run_at timestamp, layer string, check string, passed boolean, detail string")
              .write.mode("append").saveAsTable(DQ_TABLE))
        failed = [r[2] for r in self.rows if not r[3]]
        if failed:
            raise RuntimeError(f"{self.layer}: {len(failed)} data-quality check(s) failed: {failed}")
        print(f"{self.layer}: all {len(self.rows)} checks passed")
