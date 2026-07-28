[CmdletBinding()]
param(
    [Parameter()]
    [ValidateNotNullOrEmpty()]
    [string]$Distribution = "Ubuntu",

    [Parameter()]
    [switch]$SkipTests
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$wsl = Get-Command wsl.exe -ErrorAction SilentlyContinue
if ($null -eq $wsl) {
    throw "WSL is not installed. Run: wsl --install -d Ubuntu"
}
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$linuxRoot = (& $wsl.Source -d $Distribution -- wslpath -a $projectRoot).Trim()
if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($linuxRoot)) {
    throw "Could not map the project directory into WSL distribution '$Distribution'."
}
if ($linuxRoot.Contains("'")) {
    throw "Project paths containing a single quote are not supported by this setup script."
}

$skipValue = if ($SkipTests) { "1" } else { "0" }
$script = @"
set -euo pipefail
PROJECT_ROOT='$linuxRoot'
VENV_ROOT="`${NUMEN_PCQ_VENV:-`$HOME/.cache/numen-pcq/venv}"
for command_name in python3 ffmpeg ffprobe gcc g++; do
  if ! command -v "`$command_name" >/dev/null 2>&1; then
    echo "Missing WSL dependency: `$command_name" >&2
    echo "Ubuntu setup: sudo apt update && sudo apt install -y python3 python3-venv ffmpeg build-essential" >&2
    exit 2
  fi
done
python3 - <<'PY'
import sys
if sys.version_info < (3, 12):
    raise SystemExit(f'Python 3.12+ required, found {sys.version.split()[0]}')
PY
python3 -m venv "`$VENV_ROOT"
source "`$VENV_ROOT/bin/activate"
python -m pip install --upgrade pip setuptools wheel cython
CC=gcc CXX=g++ python -m pip install \
  -r "`$PROJECT_ROOT/requirements-dev.txt" \
  -r "`$PROJECT_ROOT/requirements-evaluation.txt"
if [ '$skipValue' != '1' ]; then
  cd "`$PROJECT_ROOT"
  python -m compileall -q app tests scripts
  python -m ruff check app tests scripts
  python -m pytest -q
fi
echo "PCQ WSL environment ready: `$VENV_ROOT"
echo "Activate with: source '`$VENV_ROOT/bin/activate'"
"@

$encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($script))
& $wsl.Source -d $Distribution -- bash -lc "echo '$encoded' | base64 -d | bash"
if ($LASTEXITCODE -ne 0) {
    throw "WSL PCQ environment setup failed with exit code $LASTEXITCODE."
}
