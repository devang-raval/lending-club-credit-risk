"""
Check that the gold layer is reachable the way Power BI will reach it: through a SQL warehouse.

Prints the warehouse's server hostname + HTTP path (what Power BI's Databricks connector asks for),
then runs SQL on the warehouse: row counts of every gold table, the latest data-quality results
and any parity mismatches.

    python src/check_gold.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from dbx import workspace_client  # noqa: E402


def sql(w, warehouse_id, statement):
    from databricks.sdk.service.sql import StatementState
    r = w.statement_execution.execute_statement(warehouse_id=warehouse_id, statement=statement, wait_timeout="50s")
    while r.status.state in (StatementState.PENDING, StatementState.RUNNING):
        time.sleep(3)
        r = w.statement_execution.get_statement(r.statement_id)
    if r.status.state != StatementState.SUCCEEDED:
        raise RuntimeError(f"{statement[:60]}... -> {r.status.state}: {r.status.error}")
    cols = [c.name for c in r.manifest.schema.columns]
    return cols, (r.result.data_array or []) if r.result else []


def show(title, cols, rows):
    print(f"\n{title}")
    widths = [max(len(str(x)) for x in [c, *[r[i] for r in rows]]) for i, c in enumerate(cols)]
    print("  " + "  ".join(str(c).ljust(wd) for c, wd in zip(cols, widths)))
    for r in rows:
        print("  " + "  ".join(str(x).ljust(wd) for x, wd in zip(r, widths)))


def main():
    w = workspace_client()
    whs = list(w.warehouses.list())
    for wh in whs:
        print(f"warehouse '{wh.name}': id {wh.id}, state {wh.state}, serverless {wh.enable_serverless_compute}\n"
              f"  Server hostname: {wh.odbc_params.hostname}\n  HTTP path:       {wh.odbc_params.path}")
    wh = whs[0]
    g, ops = f"{C.UC_CATALOG}.{C.UC_SCHEMA_GOLD}", f"{C.UC_CATALOG}.{C.UC_SCHEMA_OPS}"
    tables = [r[1] for r in sql(w, wh.id, f"SHOW TABLES IN {g}")[1]]
    union = " UNION ALL ".join(f"SELECT '{t}' AS gold_table, count(*) AS row_count FROM {g}.{t}" for t in sorted(tables))
    show("gold tables (queried through the SQL warehouse)", *sql(w, wh.id, union))
    show("data-quality results, latest run per layer", *sql(w, wh.id, f"""
        SELECT layer, count(*) AS checks, sum(cast(passed AS int)) AS passed
        FROM {ops}.dq_results d
        WHERE run_at = (SELECT max(run_at) FROM {ops}.dq_results x WHERE x.layer = d.layer)
        GROUP BY layer ORDER BY layer"""))
    show("parity: silver vs local loans.parquet (headline + any mismatches)", *sql(w, wh.id, f"""
        SELECT metric, local, databricks, diff, passed FROM {ops}.parity_silver_vs_local
        WHERE NOT passed OR metric IN ('rows','closed','defaults','default_rate','distinct_id','min_issue_d','max_issue_d')"""))


if __name__ == "__main__":
    main()
