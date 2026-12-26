"""
Silver: two typed tables, kept apart exactly as they are locally.

- silver.loans: origination columns + target, mirroring src/ingest.py step by step:
    1. pandas' default NA strings ("", "NA", "None", "null", ...) -> null   (read_csv does this)
    2. drop rows with no loan_status                                       (the 33 footer rows)
    3. id -> bigint, unparseable -> null                                   (pd.to_numeric(errors="coerce"))
    4. "Dec-2018" dates -> first of month, unparseable -> null             (format="%b-%Y", errors="coerce")
    5. the columns pandas parsed as numbers -> double                      (ORIGINATION_NUMERIC_COLS)
    6. every other column: strip surrounding whitespace                    (.str.strip())
    7. target from CLOSED_STATUS_MAP; open statuses -> null
- silver.loan_outcomes: payment and recovery columns, keyed by id only. Never joined into features.

Then a parity check against loans.parquet: row count, closed count, default rate,
per-column null counts, plus numeric sums, distinct counts and status counts.
"""
import sys

ROOT = sys.argv[sys.argv.index("--root") + 1]
sys.path[:0] = [f"{ROOT}/src", f"{ROOT}/pipeline"]

from pyspark.sql import functions as F  # noqa: E402

import config as C  # noqa: E402
import medallion as M  # noqa: E402

chk = M.Checks("silver")
ref = M.reference()
bronze = M.spark.table(M.BRONZE_LOANS)


def pandas_na(c):
    col = F.col(f"`{c}`")
    return F.when(col.isNull() | col.isin(C.PANDAS_NA_VALUES), F.lit(None).cast("string")).otherwise(col)


def parse_month(c):
    return F.expr(f"cast(try_to_timestamp(`{c}`, 'MMM-yyyy') as date)")


def try_cast(c, t):
    return F.expr(f"try_cast(`{c}` as {t})")


# silver.loans
cols = [c for c in bronze.columns if c in C.ORIGINATION_COLS]          # file order, like usecols in ingest.py
s = bronze.select(*[pandas_na(c).alias(c) for c in cols]).filter(F.col("loan_status").isNotNull())
typed = []
for c in cols:
    if c == C.ID_COL:
        e = try_cast(c, "bigint")
    elif c in C.DATE_COLS_RAW:
        e = parse_month(c)
    elif c in C.ORIGINATION_NUMERIC_COLS:
        e = try_cast(c, "double")
    else:
        e = F.regexp_replace(F.col(f"`{c}`"), r"^\s+|\s+$", "")
    typed.append(e.alias(c))
status_map = F.create_map(*[x for k, v in C.CLOSED_STATUS_MAP.items() for x in (F.lit(k), F.lit(v))])
loans = s.select(*typed).withColumn(C.TARGET, status_map[F.col("loan_status")].cast("tinyint"))
loans.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(M.SILVER_LOANS)
M.comment(M.SILVER_LOANS, "Typed origination columns + default target (1 charged off/default, 0 fully paid, null open). Mirrors src/ingest.py.")

# silver.loan_outcomes
ocols = [C.ID_COL, "loan_status", *C.OUTCOME_COLS, *C.OUTCOME_DATE_COLS]
o = bronze.select(*[pandas_na(c).alias(c) for c in ocols]).filter(F.col("loan_status").isNotNull())
outcomes = o.select(try_cast(C.ID_COL, "bigint").alias(C.ID_COL),
                    *[try_cast(c, "double").alias(c) for c in C.OUTCOME_COLS],
                    *[parse_month(c).alias(c) for c in C.OUTCOME_DATE_COLS])
outcomes.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(M.SILVER_OUTCOMES)
M.comment(M.SILVER_OUTCOMES, "Post-origination payments and recoveries, keyed by id. Reporting only: never a model feature.")

# data quality
L, O = M.spark.table(M.SILVER_LOANS), M.spark.table(M.SILVER_OUTCOMES)
n_bronze, n_loans, n_out = bronze.count(), L.count(), O.count()
footers = bronze.filter(pandas_na("loan_status").isNull()).count()
chk.expect("bronze -> silver drops only the footer rows", n_bronze - n_loans == footers == ref["raw"]["footer_rows"],
           f"{n_bronze:,} - {n_loans:,} = {n_bronze - n_loans} dropped; {footers} rows without loan_status; "
           f"{ref['raw']['footer_rows']} footers locally")
chk.expect("id non-null", L.filter(F.col(C.ID_COL).isNull()).count() == 0)
chk.expect("id unique", L.select(C.ID_COL).distinct().count() == n_loans)
valid_status = list(C.CLOSED_STATUS_MAP) + C.OPEN_STATUSES
bad_status = L.filter(~F.col("loan_status").isin(valid_status)).count()
chk.expect("loan_status is a known status", bad_status == 0, f"{bad_status} unknown")
chk.expect("target null exactly for open statuses",
           L.filter(F.col(C.TARGET).isNull() != F.col("loan_status").isin(C.OPEN_STATUSES)).count() == 0)
chk.expect("issue_d always parsed", L.filter(F.col("issue_d").isNull()).count() == 0)
chk.expect("outcomes: one row per loan", n_out == n_loans and O.select(C.ID_COL).distinct().count() == n_out,
           f"{n_out:,} outcome rows for {n_loans:,} loans")
chk.expect("outcomes: every id matches a loan", O.join(L, C.ID_COL, "left_anti").count() == 0)

# parity vs local loans.parquet
lp = ref["loans"]
str_cols = [c for c in L.columns if c not in C.ORIGINATION_NUMERIC_COLS + C.DATE_COLS_RAW + [C.ID_COL, C.TARGET]]
aggs = [F.count("*").alias("rows"), F.count(C.TARGET).alias("closed"), F.sum(C.TARGET).alias("defaults"),
        F.countDistinct(C.ID_COL).alias("distinct_id"),
        F.min("issue_d").cast("string").alias("min_issue_d"), F.max("issue_d").cast("string").alias("max_issue_d")]
aggs += [F.sum(F.col(f"`{c}`").isNull().cast("long")).alias(f"null__{c}") for c in L.columns]
aggs += [F.sum(c).alias(f"sum__{c}") for c in C.ORIGINATION_NUMERIC_COLS]
aggs += [F.countDistinct(c).alias(f"nunique__{c}") for c in str_cols]
got = L.agg(*aggs).first().asDict()
status_db = {r["loan_status"]: r["count"] for r in L.groupBy("loan_status").count().collect()}

rows = []


def compare(metric, local, dbx, tol=0.0):
    if isinstance(local, (int, float)) and isinstance(dbx, (int, float)) and local is not None and dbx is not None:
        diff = float(dbx) - float(local)
        ok = abs(diff) <= tol * max(1.0, abs(float(local)))
    else:
        diff, ok = None, local == dbx
    rows.append((metric, str(local), str(dbx), diff, ok))
    return ok


compare("rows", lp["rows"], got["rows"])
compare("closed", lp["closed"], got["closed"])
compare("defaults", lp["defaults"], got["defaults"])
compare("default_rate", lp["default_rate"], got["defaults"] / got["closed"], tol=1e-12)
compare("distinct_id", lp["distinct_id"], got["distinct_id"])
compare("min_issue_d", lp["min_issue_d"], got["min_issue_d"])
compare("max_issue_d", lp["max_issue_d"], got["max_issue_d"])
null_ok = [compare(f"nulls: {c}", lp["null_counts"].get(c), got[f"null__{c}"]) for c in L.columns]
sum_ok = [compare(f"sum: {c}", lp["sums"][c], got[f"sum__{c}"], tol=1e-9) for c in C.ORIGINATION_NUMERIC_COLS]
nun_ok = [compare(f"distinct: {c}", lp["nunique"][c], got[f"nunique__{c}"]) for c in str_cols]
st_ok = [compare(f"status: {k}", v, status_db.get(k, 0)) for k, v in lp["status_counts"].items()]

(M.spark.createDataFrame(rows, "metric string, local string, databricks string, diff double, passed boolean")
   .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(M.PARITY_TABLE))
for metric, local, dbx, diff, ok in rows:
    if not ok:
        print(f"  parity mismatch  {metric}: local {local} vs databricks {dbx}")
chk.expect("parity: row count", rows[0][4], f"{got['rows']:,} vs {lp['rows']:,}")
chk.expect("parity: closed count", rows[1][4], f"{got['closed']:,} vs {lp['closed']:,}")
chk.expect("parity: default rate", rows[3][4], f"{got['defaults'] / got['closed']:.6%} vs {lp['default_rate']:.6%}")
chk.expect("parity: ids and issue-date range", all(r[4] for r in rows[4:7]))
chk.expect("parity: null counts, every column", all(null_ok), f"{len(null_ok) - sum(null_ok)} of {len(null_ok)} differ")
chk.expect("parity: numeric sums (rel. 1e-9)", all(sum_ok), f"{len(sum_ok) - sum(sum_ok)} of {len(sum_ok)} differ")
chk.expect("parity: distinct values of text columns", all(nun_ok), f"{len(nun_ok) - sum(nun_ok)} of {len(nun_ok)} differ")
chk.expect("parity: counts per loan_status", all(st_ok))
chk.finish()
