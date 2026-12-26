"""
Bronze: the raw Kaggle CSV, as is, in Delta.

Every column stays a string, nothing is cleaned or dropped (the 33 footer rows
stay too). Two lineage columns are added: _source_file and _ingested_at.
CSV options match pandas' defaults: quoted fields may span lines, and a doubled
quote inside quotes is an escaped quote.
"""
import sys

ROOT = sys.argv[sys.argv.index("--root") + 1]
sys.path[:0] = [f"{ROOT}/src", f"{ROOT}/pipeline"]

from pyspark.sql import functions as F  # noqa: E402

import medallion as M  # noqa: E402

chk = M.Checks("bronze")
ref = M.reference()["raw"]

raw = (M.spark.read
       .option("header", True).option("inferSchema", False)
       .option("multiLine", True).option("quote", '"').option("escape", '"')
       .csv(M.RAW_PATH))
source_cols = raw.columns
(raw.select("*", F.col("_metadata.file_path").alias("_source_file"), F.current_timestamp().alias("_ingested_at"))
    .repartition(16)
    .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(M.BRONZE_LOANS))
M.comment(M.BRONZE_LOANS, "Raw Lending Club accepted loans 2007-2018Q4 (Kaggle), all columns as strings, no cleaning.")

t = M.spark.table(M.BRONZE_LOANS)
n = t.count()
chk.expect("row count matches the raw file", n == ref["data_rows"], f"{n:,} vs {ref['data_rows']:,} counted locally")
chk.expect("source columns match the raw header", source_cols == ref["columns"], f"{len(source_cols)} columns")
chk.expect("every source column is a string", all(t.schema[c].dataType.simpleString() == "string" for c in source_cols))
chk.expect("id never null", t.filter(F.col("id").isNull()).count() == 0)
chk.expect("lineage columns populated",
           t.filter(F.col("_source_file").isNull() | F.col("_ingested_at").isNull()).count() == 0)
chk.finish()
