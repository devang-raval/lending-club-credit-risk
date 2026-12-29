# Lending Club credit risk

If you could choose which Lending Club loans to put money into, could a model choose better than Lending Club's own grade? This project takes 2.26 million loans from the raw file to a Databricks pipeline, eight trained models and a Power BI report.

![Overview page](powerbi/images/01_overview.jpg)

**In short:** Yes. Funding the best 80% of 2015 loans by model returned 6.2% after fees. Using Lending Club's grade returned 5.8%, and funding everything 5.3%.

## What I found

- **The 20% default rate is misleading.** It only counts finished loans, and in recent years the ones that finish early are often the ones that went bad. Loans that have run their full term defaulted 14.9% of the time.
- **Lending Club's interest rate is hard to beat.** On its own it ranks 2015 loans with an AUC of 0.678. The best model gets 0.702.
- **Credit bureau data alone does slightly better than that rate.** A LightGBM model that never sees the rate or grade scores 0.688, and earns as much as the models that do.
- **At 80% funded, that model makes $13.5M more** than picking the same number of loans by grade.
- **Being choosy pays most when your money has another use.** If it doesn't, the gain is small: skipping the riskiest 5% made $196M in 2015, against $192M for funding everything. The 2014 loans wouldn't have told you to do that, because there funding everything came out slightly ahead. If the money costs 6%, funding everything loses $25M and picking by expected return about breaks even.
- **The models were too optimistic about 2015.** Losses came to $274M against $243M expected. About a third of the gap is more defaults than predicted. The rest is that each default cost more.

These are loans Lending Club had already approved, so this is about choosing between them. It says nothing about the people it turned down.

## How it works

```mermaid
flowchart LR
    A[Kaggle CSV<br/>2.26M loans] --> B[Bronze<br/>raw, all text]
    B --> C[Silver<br/>typed and checked]
    C --> D[Gold<br/>star schema]
    A --> E[Notebooks<br/>EDA, tests, features]
    E --> F[Models<br/>scores and strategies]
    F --> D
    D --> G[Power BI]
```

**Avoiding leakage.** Only columns known on the day a loan was issued can become features. Payments and recoveries are kept in a separate file and joined back at the end, to work out profit.

**Splitting by time.** I tuned on loans from January 2013 to June 2014, chose models on July to December 2014, then refitted on both and scored 2015 once. Every cut-off was fixed before I looked at 2015.

**Two sets of models.** Set A can see Lending Club's interest rate and set B can't. Each has a logistic regression, random forest, XGBoost and LightGBM.

| Scored on 282,787 loans from 2015 | AUC | Return, best 80% |
|---|---|---|
| Funding everything | | 5.30% |
| Lending Club's grade | | 5.82% |
| Interest rate alone | 0.678 | |
| A: Logistic regression | 0.697 | 6.16% |
| A: LightGBM | 0.702 | 6.24% |
| B: LightGBM | 0.688 | 6.24% |

Returns are over the life of the loan, after Lending Club's 1% fee. I kept A: Logistic regression as the main model. My rule, set before training, was that a gap under 0.005 AUC on the 2014 validation loans goes to the model you can explain line by line. On 2015 the choice cost 0.005 AUC, or about $2M in profit.

![Return and profit by share of loans funded](reports/figures/05_profit_curves_2015.png)

**Databricks.** A three-step job builds the bronze, silver and gold tables in about four minutes. It runs 40 checks and stops if one fails. The silver table has to match my local version exactly: row counts, blanks, totals and default rate.

## The report

| Page | What it shows |
|---|---|
| Overview | Lending and defaults by year and grade |
| Volume | How much was lent, when and what for |
| Grades | Whether the grades sort good loans from bad |
| Borrowers | FICO, loan size against income, new accounts, purpose |
| States | Default rate by state |
| Vintages | Each year of loans, compared at the same age |
| Models | The eight models against the interest rate alone |
| Cut-off | What a stricter cut-off gains and loses, with a slider |
| Funding | Return and profit for each strategy, with a slider |
| Losses | Expected, stressed and actual loss |
| Compare | Any measure, by any grouping |
| Explore | Decomposition tree |

Right-click a state for its own page, or hover for a card.

![Funding page](powerbi/images/09_funding.jpg)

![Models page](powerbi/images/07_models.jpg)

![Vintages page](powerbi/images/06_vintages.jpg)

More pages are in [powerbi/images](powerbi/images).

**Data model.** `fact_loans` has one row per loan, joined to date, grade, purpose, state and term. Scores and expected loss are separate tables with one row per loan and model, so the model slicer works everywhere. Three row-level security roles limit people by grade or region.

**DAX.** AUC, KS and Gini are measures, so they change with the slicers. They use one-point score bands, which is why the report can be 0.001 below the notebooks. The code is in [measures.dax](powerbi/measures.dax) and [power_query.m](powerbi/power_query.m).

The `.pbix` is 300 MB, over GitHub's file limit, so it isn't here.

## What's in the repo

| Folder | What's inside |
|---|---|
| [notebooks](notebooks) | Five notebooks, in order: EDA, statistical tests, features, modelling, business analysis |
| [src](src) | Shared Python: loading, features, training, evaluation, profit maths |
| [pipeline](pipeline) | The Databricks job |
| [models](models) | The final models. The two random forests are left out for size |
| [powerbi](powerbi) | Report pictures, DAX and Power Query |
| [reports/figures](reports/figures) | Charts from the notebooks |
| [data](data) | Small result files, and where to get the rest |

## Run it

You need Python 3.12 and a Kaggle token. On Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Databricks   # environment, packages, data
python src\ingest.py                                              # loans.parquet
python src\outcomes.py                                            # payments and recoveries
```

Then run the notebooks in order. Notebook 04 takes over an hour and logs to MLflow on Databricks, so sign in first.

For the pipeline, put your workspace address in `databricks.yml`, then:

```powershell
python src\upload_to_databricks.py
databricks bundle deploy -t dev
databricks bundle run lending_club_medallion -t dev
```

## Data

[Lending Club loan data](https://www.kaggle.com/datasets/wordsforthewise/lending-club) from Kaggle: accepted loans from 2007 to the end of 2018.
