<#
  One-time setup for the Lending Club ML project.

  Run from the project folder (VS Code terminal or PowerShell):
      powershell -ExecutionPolicy Bypass -File .\setup.ps1

  Options:
      -Databricks     also install Databricks Connect + SDK + MLflow
      -SkipDownload   skip the Kaggle download (e.g. data already in data\raw)

  What it does:
      1. finds Python (prefers 3.12)
      2. creates .venv and installs requirements
      3. registers a Jupyter kernel "Python (lending-club-ml)"
      4. downloads the Lending Club data from Kaggle into data\raw
  Safe to re-run: finished steps are skipped.
#>
param(
    [switch]$Databricks,
    [switch]$SkipDownload
)

# "Continue" so harmless stderr from native tools (such as the py launcher)
# doesn't abort the script; real failures are caught by Check() on exit codes.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot

function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }
function Check($what) {
    if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" }
}

# 1. Python
Step "Finding Python"
$pyExe = $null; $pyArgs = @()
if (Get-Command py -ErrorAction SilentlyContinue) {
    try { & py -3.12 --version 2>&1 | Out-Null } catch { }
    if ($LASTEXITCODE -eq 0) { $pyExe = "py"; $pyArgs = @("-3.12") }
}
if (-not $pyExe -and (Get-Command python -ErrorAction SilentlyContinue)) {
    $pyExe = "python"
}
if (-not $pyExe) {
    throw "Python not found. Install Python 3.12 from python.org (tick 'Add python.exe to PATH') and re-run."
}
$ver = & $pyExe @pyArgs -c "import sys; print('%d.%d' % sys.version_info[:2])"
Write-Host "Using Python $ver"
if ($Databricks -and $ver -ne "3.12") {
    Write-Warning "Databricks Connect expects Python 3.12; you have $ver. Install 3.12 if the connection check fails."
}

# 2. venv
Step "Virtual environment"
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    & $pyExe @pyArgs -m venv .venv; Check "Creating .venv"
    Write-Host "Created .venv"
} else {
    Write-Host ".venv already exists"
}

Step "Installing packages (first run takes a few minutes)"
& $venvPy -m pip install --upgrade pip --quiet; Check "pip upgrade"
& $venvPy -m pip install -r requirements.txt; Check "requirements.txt"
if ($Databricks) {
    & $venvPy -m pip install -r requirements-databricks.txt; Check "requirements-databricks.txt"
}

# 3. kernel
Step "Registering Jupyter kernel"
& $venvPy -m ipykernel install --user --name lending-club-ml --display-name "Python (lending-club-ml)"
Check "Kernel install"

# 4. data
if (-not $SkipDownload) {
    Step "Lending Club data"
    $existing = Get-ChildItem "data\raw" -Recurse -File -Filter "accepted_2007_to_2018*" -ErrorAction SilentlyContinue
    $kaggleDir   = Join-Path $env:USERPROFILE ".kaggle"
    $hasKey = (Test-Path (Join-Path $kaggleDir "access_token")) -or `
              (Test-Path (Join-Path $kaggleDir "kaggle.json")) -or `
              $env:KAGGLE_API_TOKEN -or $env:KAGGLE_USERNAME
    if ($existing) {
        Write-Host "Data already in data\raw - skipping download"
    } elseif (-not $hasKey) {
        Write-Warning "No Kaggle API token found in $kaggleDir."
        Write-Warning "Kaggle -> Settings -> API -> Generate New Token, copy it, then run:"
        Write-Warning "  New-Item -ItemType Directory -Force `"$kaggleDir`" | Out-Null"
        Write-Warning "  Set-Content `"$kaggleDir\access_token`" '<paste token here>' -NoNewline"
        Write-Warning "and re-run this script."
    } else {
        Write-Host "Downloading (~1.3 GB zip, several GB unzipped) ..."
        & (Join-Path $PSScriptRoot ".venv\Scripts\kaggle.exe") datasets download -d wordsforthewise/lending-club -p data\raw --unzip
        Check "Kaggle download"
    }
}

Step "Done"
Write-Host "Next: python src\ingest.py   (builds data\processed\loans.parquet)"
if ($Databricks) { Write-Host "Then: python src\check_databricks.py   (after signing in via the Databricks extension)" }
