"""
Gold: Power BI-ready star schema.

- fact_loans          one row per loan in the full 2.26M book: origination fields, status, target,
                      funded amount, model-population flag and split. Free text (emp_title, title) left out.
- dim_date            month grain, with the model split each month belongs to
- dim_grade           sub-grades A1..G5 with grade and ranks
- dim_purpose         loan purposes with readable labels
- dim_state           US states (+ DC) with name and census region
- agg_vintage_grade   issue quarter x grade x term: volume, $ funded, closed share, default rate
- agg_vintage_curves  issue quarter x term x months on book: cumulative default rate (observed months only)
- fact_scores         model predictions, long: one row per loan x model (raw and recalibrated PD)
- fact_expected_loss  expected loss as a range: base and drift-stressed, long by model
- strategy_results, profit_curves   strategy tables, as saved locally
"""
import sys
from functools import reduce

ROOT = sys.argv[sys.argv.index("--root") + 1]
sys.path[:0] = [f"{ROOT}/src", f"{ROOT}/pipeline"]

from pyspark.sql import Window  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

import config as C  # noqa: E402
import medallion as M  # noqa: E402
from reference_data import STATES, SUBGRADES  # noqa: E402

spark = M.spark
chk = M.Checks("gold")
ref = M.reference()
L, O = spark.table(M.SILVER_LOANS), spark.table(M.SILVER_OUTCOMES)


def save(df, name, text):
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(M.gold(name))
    M.comment(M.gold(name), text)
    return spark.table(M.gold(name))


def in_window(col, lo, hi, lo_inclusive=True):
    lower = (col >= F.lit(lo).cast("date")) if lo_inclusive else (col > F.lit(lo).cast("date"))
    return lower & (col <= F.lit(hi).cast("date"))


def split_of(col):
    """Same windows as population.assign_split."""
    return (F.when(in_window(col, C.MODEL_ISSUE_START, C.TRAIN_END), "train")
             .when(in_window(col, C.TRAIN_END, C.VALID_END, lo_inclusive=False), "valid")
             .when(in_window(col, C.VALID_END, C.TEST_END, lo_inclusive=False), "test"))


# fact_loans
in_pop = ((F.col("term") == C.MODEL_TERM) & (F.col("application_type") == C.MODEL_APPLICATION_TYPE)
          & F.col(C.TARGET).isNotNull() & split_of(F.col("issue_d")).isNotNull())
fact = (L.drop("emp_title", "title")
         .join(O.select(C.ID_COL, "funded_amnt"), C.ID_COL, "left")
         .withColumn("issue_year", F.year("issue_d"))
         .withColumn("issue_quarter", F.trunc("issue_d", "quarter"))
         .withColumn("term_months", F.regexp_extract("term", r"(\d+)", 1).cast("int"))
         .withColumn("fico_mid", (F.col("fico_range_low") + F.col("fico_range_high")) / 2)
         .withColumn("is_closed", F.col(C.TARGET).isNotNull())
         .withColumn("in_model_population", in_pop)
         .withColumn("model_split", F.when(in_pop, split_of(F.col("issue_d")))))
fact = save(fact, "fact_loans", "One row per Lending Club loan (2007-2018Q4): origination fields, status, default target, "
                                "funded amount, model population flag and split. Keys: issue_d -> dim_date.month_start, "
                                "sub_grade -> dim_grade, purpose -> dim_purpose, addr_state -> dim_state.")

# dimensions
lo, hi = fact.agg(F.min("issue_d"), F.max("issue_d")).first()
dim_date = (spark.sql(f"select explode(sequence(date'{lo}', date'{hi}', interval 1 month)) as month_start")
            .withColumn("year", F.year("month_start"))
            .withColumn("quarter", F.quarter("month_start"))
            .withColumn("month", F.month("month_start"))
            .withColumn("month_name", F.date_format("month_start", "MMM"))
            .withColumn("year_quarter", F.concat_ws("-Q", F.col("year").cast("string"), F.col("quarter").cast("string")))
            .withColumn("quarter_start", F.trunc("month_start", "quarter"))
            .withColumn("model_split", split_of(F.col("month_start"))))
dim_date = save(dim_date, "dim_date", "Calendar at month grain (issue months). model_split marks the train/valid/test windows.")

dim_grade = save(spark.createDataFrame([(s, s[0], i + 1, "ABCDEFG".index(s[0]) + 1) for i, s in enumerate(SUBGRADES)],
                                       "sub_grade string, grade string, sub_grade_rank int, grade_rank int"),
                 "dim_grade", "LC sub-grades A1..G5 (rank 1 = safest).")

dim_purpose = save(fact.select("purpose").where(F.col("purpose").isNotNull()).distinct()
                   .withColumn("purpose_label", F.initcap(F.regexp_replace("purpose", "_", " "))),
                   "dim_purpose", "Loan purposes as listed by the borrower.")

dim_state = save(spark.createDataFrame([(k, n, r) for k, (n, r) in STATES.items()],
                                       "addr_state string, state_name string, census_region string"),
                 "dim_state", "US states + DC with census region.")

# portfolio aggregates
agg = (fact.groupBy(F.col("issue_quarter").alias("vintage_quarter"), "grade", "term")
           .agg(F.count("*").alias("loans"),
                F.sum("funded_amnt").alias("funded_usd"),
                F.sum(F.col("is_closed").cast("int")).alias("closed_loans"),
                F.sum(C.TARGET).alias("defaults"),
                F.avg("int_rate").alias("avg_int_rate"))
           .withColumn("closed_share", F.col("closed_loans") / F.col("loans"))
           .withColumn("default_rate_closed", F.expr("try_divide(defaults, closed_loans)")))   # ANSI-safe: no closed loans -> null
agg = save(agg, "agg_vintage_grade",
           "Issue quarter x grade x term: volume, $ funded, closed share, default rate among closed loans. "
           "Recent vintages are mostly open, so their closed default rate over-represents early defaults.")

# Vintage curves. Default timing proxy: months from issue to the last payment received (0 if none).
cutoff = O.agg(F.max("last_pymnt_d")).first()[0]
d = fact.select(C.ID_COL, "issue_d", "issue_quarter", "term", C.TARGET).join(
    O.select(C.ID_COL, "last_pymnt_d"), C.ID_COL, "left")
sizes = d.groupBy("issue_quarter", "term").agg(F.count("*").alias("loans"))
mob = F.greatest(F.lit(0), F.coalesce(F.floor(F.months_between("last_pymnt_d", "issue_d")).cast("int"), F.lit(0)))
dflt = (d.where(F.col(C.TARGET) == 1).withColumn("months_on_book", mob)
         .groupBy("issue_quarter", "term", "months_on_book").agg(F.count("*").alias("new_defaults")))
grid = sizes.crossJoin(spark.range(0, 73).select(F.col("id").cast("int").alias("months_on_book")))
w = Window.partitionBy("issue_quarter", "term").orderBy("months_on_book")
curves = (grid.join(dflt, ["issue_quarter", "term", "months_on_book"], "left").fillna(0, ["new_defaults"])
              .withColumn("cum_defaults", F.sum("new_defaults").over(w))
              .withColumn("cum_default_rate", F.col("cum_defaults") / F.col("loans"))
              .withColumn("observable_months",
                          F.floor(F.months_between(F.lit(cutoff), F.add_months("issue_quarter", 2))).cast("int"))
              .where(F.col("months_on_book") <= F.col("observable_months"))
              .withColumnRenamed("issue_quarter", "vintage_quarter"))
curves = save(curves, "agg_vintage_curves",
              f"Cumulative default rate by issue quarter, term and months on book, up to the data cut-off ({cutoff}). "
              "Default month approximated by the last payment month, so curves run a few months early.")

# model + business tables
scores = spark.read.parquet(f"{M.MODEL_DIR}/scores.parquet")
models = sorted({c[2:].rsplit("_", 1)[0] for c in scores.columns if c.startswith("p_")})
fact_scores = reduce(lambda a, b: a.unionByName(b), [
    scores.select(C.ID_COL, "split", F.lit(m).alias("model"),
                  F.lit(m.split("_")[0] if "_" in m else "benchmark").alias("track"),
                  F.col(f"p_{m}_raw").alias("pd_raw"), F.col(f"p_{m}_recal").alias("pd_recal"))
    for m in models])
fact_scores = save(fact_scores, "fact_scores",
                   "Predicted default probabilities, one row per loan x model. valid = H2 2014 (train-only fits), "
                   "test = 2015 (2013-14 refits). pd_recal includes the validation-estimated intercept shift.")

el = spark.read.parquet(f"{M.MODEL_DIR}/loan_expected_loss.parquet")
el_models = [c[3:] for c in el.columns if c.startswith("pd_")]


def opt(c):
    return F.col(c) if c in el.columns else F.lit(None).cast("double")


fact_el = reduce(lambda a, b: a.unionByName(b), [
    el.select(C.ID_COL, "split", F.lit(k).alias("model"), F.col(f"pd_{k}").alias("pd"), "funded_amnt", "ead_frac",
              F.col(f"el_usd_{k}").alias("el_base_usd"), opt(f"el_usd_{k}_stress").alias("el_drift_usd"),
              (opt("exp_ret") if k == "B_lgbm" else F.lit(None).cast("double")).alias("exp_ret"),
              (opt("exp_ret_stress") if k == "B_lgbm" else F.lit(None).cast("double")).alias("exp_ret_drift"))
    for k in el_models])
fact_el = save(fact_el, "fact_expected_loss",
               "Expected loss per loan and model, as a range: el_base_usd (PD x LGD x EAD) and el_drift_usd "
               "(PD stressed by the H2 2014 -> 2015 default-rate rise; 2015 only). 2015 realised loss ran ~12% above base.")

strategy = save(spark.read.parquet(f"{M.MODEL_DIR}/strategy_results.parquet"), "strategy_results",
                "Investor strategies: matched funding shares, frozen validation cut-offs, hurdles. "
                "Lead with return_net_fee (net of LC's 1% service fee).")
curves_pc = save(spark.read.parquet(f"{M.MODEL_DIR}/profit_curves.parquet"), "profit_curves",
                 "Profit curves: return and profit by share funded, per strategy, valid and 2015.")

# data quality
n_fact, n_silver = fact.count(), L.count()
chk.expect("fact_loans: one row per silver loan", n_fact == n_silver, f"{n_fact:,} vs {n_silver:,}")
chk.expect("fact_loans: id unique", fact.select(C.ID_COL).distinct().count() == n_fact)
for name, dim, key in [("dim_date", dim_date, "month_start"), ("dim_grade", dim_grade, "sub_grade"),
                       ("dim_purpose", dim_purpose, "purpose"), ("dim_state", dim_state, "addr_state")]:
    chk.expect(f"{name}: key unique", dim.select(key).distinct().count() == dim.count())
for fk, dim, key in [("issue_d", dim_date, "month_start"), ("sub_grade", dim_grade, "sub_grade"),
                     ("purpose", dim_purpose, "purpose"), ("addr_state", dim_state, "addr_state")]:
    keys = dim.select(F.col(key).alias("_dim_key"))
    orphans = fact.where(F.col(fk).isNotNull()).join(keys, F.col(fk) == F.col("_dim_key"), "left_anti").count()
    chk.expect(f"fact_loans.{fk} -> {key}: no orphans", orphans == 0, f"{orphans} orphan rows")
pop = {r["model_split"]: r["count"] for r in fact.where("in_model_population").groupBy("model_split").count().collect()}
chk.expect("model population per split matches local", pop == ref["population"], f"{pop} vs {ref['population']}")
tot = agg.agg(F.sum("loans"), F.sum("closed_loans"), F.sum("defaults")).first()
fx = fact.agg(F.count("*"), F.sum(F.col("is_closed").cast("int")), F.sum(C.TARGET)).first()
chk.expect("agg_vintage_grade adds up to fact_loans", tuple(tot) == tuple(fx), f"{tuple(tot)} vs {tuple(fx)}")
chk.expect("vintage curves are non-decreasing and <= 1",
           curves.where(F.col("cum_default_rate") > 1).count() == 0
           and curves.withColumn("prev", F.lag("cum_defaults").over(
               Window.partitionBy("vintage_quarter", "term").orderBy("months_on_book")))
                     .where(F.col("cum_defaults") < F.col("prev")).count() == 0)
man = ref["model_outputs"]
chk.expect("fact_scores rows = scores rows x models", fact_scores.count() == man["scores"] * len(models),
           f"{len(models)} models")
chk.expect("fact_expected_loss rows = loans x models", fact_el.count() == man["loan_expected_loss"] * len(el_models))
chk.expect("strategy_results rows match local", strategy.count() == man["strategy_results"])
chk.expect("profit_curves rows match local", curves_pc.count() == man["profit_curves"])
chk.expect("every scored loan exists in fact_loans", fact_scores.join(fact, C.ID_COL, "left_anti").count() == 0)
chk.expect("EL range is ordered (drift >= base)",
           fact_el.where(F.col("el_drift_usd") < F.col("el_base_usd") - 1e-6).count() == 0)
chk.finish()
