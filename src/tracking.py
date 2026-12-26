"""
MLflow tracking on Databricks.

Auth comes from the ~/.databrickscfg profile the Databricks VS Code extension
created (OAuth, token kept in the OS keyring). That profile uses
auth_type = databricks-cli, so the SDK needs the Databricks CLI; if it isn't on
PATH we point it at the copy bundled inside the VS Code extension.

    from tracking import setup_mlflow
    exp = setup_mlflow()          # sets tracking URI + /Users/<you>/lending-club-credit-risk
"""
import os

# Quiet MLflow's start-up messages. Must be set before importing mlflow.
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")   # no "View run at ..." per run

import logging  # noqa: E402
import time  # noqa: E402

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402

logging.getLogger("mlflow").setLevel(logging.WARNING)   # no per-run "View run at ..." chatter

from config import DATABRICKS_PROFILE, MLFLOW_EXPERIMENT_NAME  # noqa: E402
from dbx import workspace_client  # noqa: E402  (auth, bundled CLI, retry / fail-fast on expired sign-in)


def setup_mlflow(experiment_name: str = MLFLOW_EXPERIMENT_NAME, profile: str = DATABRICKS_PROFILE):
    """Point MLflow at the Databricks workspace and select (or create) the experiment."""
    user = workspace_client(profile).current_user.me().user_name
    mlflow.set_tracking_uri("databricks")
    return mlflow.set_experiment(f"/Users/{user}/{experiment_name}")


def log_df(df: pd.DataFrame, path: str) -> None:
    """Log a table as a CSV artifact on the active run."""
    mlflow.log_text(df.to_csv(), path)


# Retry-safe logging. The OAuth token refreshes through the CLI, and the refresh
# call to the workspace's OAuth endpoint has failed intermittently for a few
# minutes at a time ("context canceled"), which killed a 70-minute run. So every
# run is logged in one atomic block: compute first, then log; on any error the
# half-written run is deleted and the whole block retried with growing back-off
# (30 + 60 + ... + 150 s = 7.5 min in total before giving up).
RETRIES, BACKOFF_S = 6, 30


def log_run(run_name, tags=None, params=None, metrics=None, tables=None, figures=None,
            sk_model=None, code_paths=None, parent_run_id=None):
    """Create one complete MLflow run (retrying on failure). Returns the run id."""
    from mlflow.tracking import MlflowClient
    tags = dict(tags or {})
    if parent_run_id:
        tags["mlflow.parentRunId"] = parent_run_id      # shows as a child run in the UI
    for attempt in range(RETRIES):
        run_id = None
        try:
            with mlflow.start_run(run_name=run_name, tags=tags) as run:
                run_id = run.info.run_id
                if params:
                    mlflow.log_params(params)
                if metrics:
                    mlflow.log_metrics(metrics)
                for path, df in (tables or {}).items():
                    log_df(df, path)
                for path, fig in (figures or {}).items():
                    mlflow.log_figure(fig, path)
                if sk_model is not None:
                    mlflow.sklearn.log_model(sk_model, name="model", code_paths=code_paths,
                                             serialization_format="cloudpickle")
            return run_id
        except Exception as e:  # noqa: BLE001 - any auth/network/API error
            if run_id:
                try:
                    MlflowClient().delete_run(run_id)
                except Exception:  # noqa: BLE001
                    pass
            if attempt == RETRIES - 1:
                raise
            wait = BACKOFF_S * (attempt + 1)
            print(f"  ! MLflow logging failed for '{run_name}' ({type(e).__name__}); retry in {wait}s")
            time.sleep(wait)


def add_to_run(run_id, metrics=None, tables=None, figures=None, tags=None):
    """Add metrics/artifacts/tags to an existing run (retrying on failure)."""
    from mlflow.tracking import MlflowClient
    for attempt in range(RETRIES):
        try:
            c = MlflowClient()
            for k, v in (metrics or {}).items():
                c.log_metric(run_id, k, float(v))
            for path, df in (tables or {}).items():
                c.log_text(run_id, df.to_csv(), path)
            for path, fig in (figures or {}).items():
                c.log_figure(run_id, fig, path)
            for k, v in (tags or {}).items():
                c.set_tag(run_id, k, v)
            return
        except Exception as e:  # noqa: BLE001
            if attempt == RETRIES - 1:
                raise
            wait = BACKOFF_S * (attempt + 1)
            print(f"  ! MLflow update failed for run {run_id[:8]} ({type(e).__name__}); retry in {wait}s")
            time.sleep(wait)
