"""
Databricks auth helper shared by MLflow tracking and the Databricks scripts.

Auth comes from the ~/.databrickscfg profile the Databricks VS Code extension
created (OAuth, token in the OS keyring, auth_type = databricks-cli). That needs
the Databricks CLI; if it isn't on PATH we point the SDK at the copy bundled
inside the VS Code extension.

    from dbx import workspace_client, cli_path
    w = workspace_client()
"""
import glob
import os
import shutil
import time
from pathlib import Path

from config import DATABRICKS_PROFILE

RETRIES, BACKOFF_S = 6, 30     # the OAuth refresh has failed transiently for minutes at a time


def cli_path():
    """The Databricks CLI: on PATH if installed, else the one inside the VS Code extension."""
    found = shutil.which("databricks")
    if found:
        return found
    pattern = str(Path.home() / ".vscode" / "extensions" / "databricks.databricks-*" / "bin" / "databricks.exe")
    hits = sorted(glob.glob(pattern))
    if not hits:
        raise RuntimeError("Databricks CLI not found: install it or the Databricks VS Code extension")
    return hits[-1]


def configure_auth(profile: str = DATABRICKS_PROFILE) -> None:
    os.environ.setdefault("DATABRICKS_CONFIG_PROFILE", profile)
    if "DATABRICKS_CLI_PATH" not in os.environ and not shutil.which("databricks"):
        os.environ["DATABRICKS_CLI_PATH"] = cli_path()


NEEDS_LOGIN = ("refresh token is invalid", "auth login", "invalid_grant")


def needs_login(e: Exception) -> bool:
    """A dead refresh token won't fix itself: no point retrying, the user has to sign in again."""
    return any(s in str(e) for s in NEEDS_LOGIN)


def workspace_client(profile: str = DATABRICKS_PROFILE):
    """An authenticated WorkspaceClient, retrying the token refresh if it fails transiently."""
    configure_auth(profile)
    from databricks.sdk import WorkspaceClient
    for attempt in range(RETRIES):
        try:
            w = WorkspaceClient()
            w.current_user.me()
            return w
        except Exception as e:  # noqa: BLE001
            if needs_login(e):
                raise RuntimeError("Databricks sign-in expired: sign in again through the Databricks "
                                   f"VS Code extension (or `databricks auth login --profile {profile}`)") from None
            if attempt == RETRIES - 1:
                raise
            wait = BACKOFF_S * (attempt + 1)
            print(f"  ! Databricks connection failed ({type(e).__name__}); retry in {wait}s")
            time.sleep(wait)
