# Data

The loan file is too big for GitHub, so it isn't here. Get it from Kaggle: [Lending Club loan data](https://www.kaggle.com/datasets/wordsforthewise/lending-club). `setup.ps1` downloads it into `data/raw` if you have a Kaggle token, or put `accepted_2007_to_2018Q4.csv.gz` there yourself.

**Licence:** the Kaggle page lists it as [CC0 (public domain)](https://creativecommons.org/publicdomain/zero/1.0/), checked in December 2026. The person who uploaded it to Kaggle chose that label, not LendingClub. The loan file itself isn't shared here, only results made from it and a five-row preview in notebook 01.

What is in `processed`:

| File | What it is |
|---|---|
| `strategy_results.parquet` | Each funding strategy, for the second half of 2014 and for 2015 |
| `profit_curves.parquet` | Return and profit at every share of loans funded |
| `parity/reference.json` | Row counts, nulls and sums the Databricks tables have to match |

These are made when you run the project:

| File | Made by | Size |
|---|---|---|
| `loans.parquet` | `src/ingest.py` | 122 MB |
| `loan_outcomes.parquet` | `src/outcomes.py` | 13 MB |
| `scores.parquet` | notebook 04 | 50 MB |
| `loan_expected_loss.parquet` | notebook 05 | 40 MB |
