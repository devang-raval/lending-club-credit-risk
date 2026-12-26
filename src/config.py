"""
Shared paths and constants for the Lending Club credit-risk pipeline.

Everything that more than one script/notebook needs lives here, so a change
(new column, different target rule) happens in one place.
"""
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"              # Kaggle download lands here (too big for the repo)
PROCESSED_DIR = DATA_DIR / "processed"  # parquet outputs
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
POWERBI_DIR = ROOT / "powerbi"

LOANS_PARQUET = PROCESSED_DIR / "loans.parquet"
SCORES_PARQUET = PROCESSED_DIR / "scores.parquet"   # model predictions (valid + 2015 test), used in notebook 05

# Realised outcomes are post-origination (leakage) columns: they sit in
# their own file, keyed by id, and are joined to scores only inside the business
# analysis. They never feed features.py.
OUTCOMES_PARQUET = PROCESSED_DIR / "loan_outcomes.parquet"
LOAN_EL_PARQUET = PROCESSED_DIR / "loan_expected_loss.parquet"        # per-loan PD/LGD/EAD/EL, no outcomes
STRATEGY_RESULTS_PARQUET = PROCESSED_DIR / "strategy_results.parquet"  # strategy x share x split
PROFIT_CURVES_PARQUET = PROCESSED_DIR / "profit_curves.parquet"
OUTCOME_COLS = [
    "funded_amnt",              # amount LC actually lent (can be below loan_amnt)
    "total_pymnt", "total_rec_prncp", "total_rec_int", "total_rec_late_fee",
    "recoveries", "collection_recovery_fee",
]
OUTCOME_DATE_COLS = ["last_pymnt_d"]   # silver.loan_outcomes only: timing of defaults for vintage curves

# Databricks medallion pipeline (Unity Catalog names)
UC_CATALOG = "workspace"
UC_SCHEMA_OPS = "lending_club"                 # volumes + parity / data-quality results
UC_SCHEMA_BRONZE = "lending_club_bronze"
UC_SCHEMA_SILVER = "lending_club_silver"
UC_SCHEMA_GOLD = "lending_club_gold"
UC_VOLUME_RAW = "raw"                          # the Kaggle .csv.gz
UC_VOLUME_MODEL = "model_outputs"              # model and strategy parquet + local reference profiles
RAW_GZ_NAME = "accepted_2007_to_2018Q4.csv.gz"
PARITY_DIR = PROCESSED_DIR / "parity"          # local reference profiles uploaded for the parity checks
MODEL_OUTPUT_FILES = {                         # gold table name -> local parquet
    "scores": SCORES_PARQUET, "strategy_results": STRATEGY_RESULTS_PARQUET,
    "profit_curves": PROFIT_CURVES_PARQUET, "loan_expected_loss": LOAN_EL_PARQUET,
}

# MLflow on Databricks (see src/tracking.py)
DATABRICKS_PROFILE = "DEFAULT"                  # profile in ~/.databrickscfg
MLFLOW_EXPERIMENT_NAME = "lending-club-credit-risk"   # lives under /Users/<you>/

RAW_FILE_PATTERN = "accepted_2007_to_2018*"   # matches .csv and .csv.gz

# Modelling constants
RANDOM_STATE = 42
ID_COL = "id"
DATE_COL = "issue_d"
TARGET = "default"   # 1 = Charged Off / Default, 0 = Fully Paid, NA = loan still open

# Only closed loans get a label. Current / Late / Grace-period loans haven't
# resolved yet, so labelling them would be guessing.
CLOSED_STATUS_MAP = {
    "Fully Paid": 0,
    "Charged Off": 1,
    "Default": 1,
    "Does not meet the credit policy. Status:Fully Paid": 0,
    "Does not meet the credit policy. Status:Charged Off": 1,
}

# Columns
# Rule: keep only what Lending Club knew at the moment the loan was issued.
# Anything recorded after issuance (payments, recoveries, last FICO pull...)
# leaks the outcome into the features.
ORIGINATION_COLS = [
    # identifiers / dates
    "id", "issue_d",
    # outcome (used to build TARGET, never as a feature)
    "loan_status",
    # loan terms
    "loan_amnt", "term", "int_rate", "installment", "grade", "sub_grade",
    "purpose", "title", "initial_list_status", "application_type",
    # borrower profile
    "emp_title", "emp_length", "home_ownership", "annual_inc",
    "verification_status", "zip_code", "addr_state", "dti",
    "annual_inc_joint", "dti_joint",
    # credit bureau at application
    "fico_range_low", "fico_range_high", "earliest_cr_line",
    "delinq_2yrs", "inq_last_6mths", "mths_since_last_delinq",
    "mths_since_last_record", "open_acc", "pub_rec", "revol_bal",
    "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies",
    "tot_cur_bal", "total_rev_hi_lim", "acc_open_past_24mths",
    "bc_util", "num_actv_rev_tl", "percent_bc_gt_75", "avg_cur_bal",
]

# Documented so nobody adds them back by accident. Never use as features.
LEAKAGE_COLS = [
    "funded_amnt_inv", "out_prncp", "out_prncp_inv", "total_pymnt",
    "total_pymnt_inv", "total_rec_prncp", "total_rec_int",
    "total_rec_late_fee", "recoveries", "collection_recovery_fee",
    "last_pymnt_d", "last_pymnt_amnt", "next_pymnt_d", "last_credit_pull_d",
    "last_fico_range_high", "last_fico_range_low", "pymnt_plan",
    "hardship_flag", "debt_settlement_flag", "settlement_status",
]

DATE_COLS_RAW = ["issue_d", "earliest_cr_line"]   # stored as "Dec-2018"

# What pandas.read_csv parsed as numbers in ingest.py (float64 in loans.parquet; id becomes Int64).
# The Databricks silver layer casts exactly these, so both sides type the data the same way.
ORIGINATION_NUMERIC_COLS = [
    "loan_amnt", "int_rate", "installment", "annual_inc", "dti", "delinq_2yrs", "fico_range_low",
    "fico_range_high", "inq_last_6mths", "mths_since_last_delinq", "mths_since_last_record", "open_acc",
    "pub_rec", "revol_bal", "revol_util", "total_acc", "annual_inc_joint", "dti_joint", "tot_cur_bal",
    "total_rev_hi_lim", "acc_open_past_24mths", "avg_cur_bal", "bc_util", "mort_acc", "num_actv_rev_tl",
    "percent_bc_gt_75", "pub_rec_bankruptcies",
]
# Statuses a loan can have while still open (target = NA). With CLOSED_STATUS_MAP this is every valid status.
OPEN_STATUSES = ["Current", "In Grace Period", "Late (16-30 days)", "Late (31-120 days)"]
# pandas.read_csv turns these strings into NaN by default; silver does the same to mirror ingest.py.
PANDAS_NA_VALUES = ["", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND",
                    "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null"]

# Modelling population & time split (chosen after the EDA)
# 36-month loans only: 60-month vintages from 2014-15 are too censored to label.
MODEL_TERM = "36 months"
MODEL_APPLICATION_TYPE = "Individual"   # joint apps only start late 2015 -> out of scope
MODEL_ISSUE_START = "2013-01-01"   # bureau fields (tot_cur_bal, bc_util...) start ~2012
TRAIN_END = "2014-06-01"           # train:    issue_d <= Jun 2014
VALID_END = "2014-12-01"           # validate: Jul 2014 - Dec 2014
TEST_END = "2015-12-01"            # test:     2015 (untouched until final comparison)

# Dropped in every track
DROP_ALWAYS = ["initial_list_status", "title"]   # time proxy / duplicate of purpose

# Track A keeps LC's interest rate; track B removes all LC pricing.
# installment = f(loan_amnt, int_rate, term), so it carries the rate into track B.
# Notebook 02 showed it adds nothing over int_rate in A either -> A = B + int_rate.
TRACK_EXCLUDE = {
    "A": ["grade", "sub_grade", "installment"],
    "B": ["int_rate", "grade", "sub_grade", "installment"],
}
