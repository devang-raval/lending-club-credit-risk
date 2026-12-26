// Lending Club credit risk: Power Query
// Every table is a straight import from the gold layer in Databricks (built by pipeline/gold.py).
// The cleaning happens in the pipeline, so there are no steps here beyond picking the table.
//
// Set these two to your own SQL warehouse (python src/check_gold.py prints them).

// ServerHostname
"<your-workspace>.cloud.databricks.com"

// HttpPath
"/sql/1.0/warehouses/<warehouse-id>"


// fact_loans
let
    Source = DatabricksMultiCloud.Catalogs(ServerHostname, HttpPath, [Catalog = null, Database = null, Implementation = "2.0"]),
    Catalog = Source{[Name = "workspace", Kind = "Database"]}[Data],
    Gold = Catalog{[Name = "lending_club_gold", Kind = "Schema"]}[Data],
    fact_loans = Gold{[Name = "fact_loans", Kind = "Table"]}[Data]
in
    fact_loans


// The other tables use the same query with a different name:
//   fact_scores
//   fact_expected_loss
//   strategy_results
//   profit_curves
//   agg_vintage_grade
//   agg_vintage_curves
//   dim_date
//   dim_grade
//   dim_purpose
//   dim_state
