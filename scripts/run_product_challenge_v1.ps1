[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Corpus,

    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string]$HardwareLabel,

    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string]$ModelRevision,

    [Parameter()]
    [string]$ModelPath,

    [Parameter()]
    [string]$OutputRoot = "benchmarks/runs",

    [Parameter()]
    [ValidateSet("max_quality", "balanced", "balanced_batch", "long_cpu")]
    [string]$Profile = "max_quality",

    [Parameter()]
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$Device = "auto",

    [Parameter()]
    [ValidateSet("calibration", "validation", "test")]
    [string]$Split = "test",

    [Parameter()]
    [int]$Seed = 20260720,

    [Parameter()]
    [ValidateRange(3, 20)]
    [int]$WarmRuns = 3,

    [Parameter()]
    [string]$BaselineRun,

    [Parameter()]
    [string]$BaselineStability,

    [Parameter()]
    [switch]$UseWsl,

    [Parameter()]
    [ValidateNotNullOrEmpty()]
    [string]$WslDistribution = "Ubuntu",

    [Parameter()]
    [switch]$PreflightOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$python = $null
if (-not $UseWsl) {
    $venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $venvPython -PathType Leaf) {
        $python = $venvPython
    } else {
        $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
        if ($null -eq $pythonCommand) {
            throw "Python was not found. Create .venv or add Python 3.12+ to PATH."
        }
        $python = $pythonCommand.Source
    }
}

$runner = Join-Path $PSScriptRoot "run_product_challenge_v1.py"
if (-not (Test-Path -LiteralPath $runner -PathType Leaf)) {
    throw "PCQ runner is missing: $runner"
}
if ([string]::IsNullOrWhiteSpace($BaselineRun) -xor [string]::IsNullOrWhiteSpace($BaselineStability)) {
    throw "BaselineRun and BaselineStability must be supplied together."
}

$env:NUMEN_MODEL_REVISION = $ModelRevision
if (-not $UseWsl -and -not [string]::IsNullOrWhiteSpace($ModelPath)) {
    $env:NUMEN_MODEL_PATH = [IO.Path]::GetFullPath($ModelPath)
}

$runnerArguments = @(
    "--corpus", $Corpus,
    "--hardware-label", $HardwareLabel,
    "--model-revision", $ModelRevision,
    "--output-root", $OutputRoot,
    "--profile", $Profile,
    "--device", $Device,
    "--split", $Split,
    "--seed", $Seed.ToString(),
    "--warm-runs", $WarmRuns.ToString()
)
if (-not [string]::IsNullOrWhiteSpace($ModelPath)) {
    $runnerArguments += @("--model-path", $ModelPath)
}
if (-not [string]::IsNullOrWhiteSpace($BaselineRun)) {
    $runnerArguments += @(
        "--baseline-run", $BaselineRun,
        "--baseline-stability", $BaselineStability
    )
}
if ($PreflightOnly) {
    $runnerArguments += "--preflight-only"
}

Push-Location $projectRoot
try {
    if ($UseWsl) {
        $wsl = Get-Command wsl.exe -ErrorAction SilentlyContinue
        if ($null -eq $wsl) {
            throw "WSL is not installed. Run: wsl --install -d Ubuntu"
        }
        $linuxRoot = (& $wsl.Source -d $WslDistribution -- wslpath -a $projectRoot).Trim()
        if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($linuxRoot)) {
            throw "Could not map the project into WSL distribution '$WslDistribution'."
        }

        function Convert-ToWslArgumentPath([string]$Value) {
            if ([string]::IsNullOrWhiteSpace($Value)) {
                return $Value
            }
            if ([IO.Path]::IsPathRooted($Value)) {
                $converted = (& $wsl.Source -d $WslDistribution -- wslpath -a ([IO.Path]::GetFullPath($Value))).Trim()
                if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($converted)) {
                    throw "Could not map path into WSL: $Value"
                }
                return $converted
            }
            return $Value.Replace([char]92, [char]47)
        }

        for ($index = 0; $index -lt $runnerArguments.Count; $index++) {
            if ($runnerArguments[$index] -in @(
                "--corpus",
                "--output-root",
                "--model-path",
                "--baseline-run",
                "--baseline-stability"
            )) {
                $runnerArguments[$index + 1] = Convert-ToWslArgumentPath $runnerArguments[$index + 1]
                $index++
            }
        }

        $previousWslEnv = $env:WSLENV
        $env:WSLENV = if ([string]::IsNullOrWhiteSpace($previousWslEnv)) {
            "HF_TOKEN/u"
        } else {
            "${previousWslEnv}:HF_TOKEN/u"
        }
        $bashCommand = @'
set -euo pipefail
VENV_PYTHON="${NUMEN_PCQ_VENV:-$HOME/.cache/numen-pcq/venv}/bin/python"
if [ ! -x "$VENV_PYTHON" ]; then
  echo "PCQ WSL environment is missing. Run scripts/setup_pcq_wsl.ps1 first." >&2
  exit 2
fi
exec "$VENV_PYTHON" scripts/run_product_challenge_v1.py "$@"
'@
        try {
            & $wsl.Source -d $WslDistribution --cd $linuxRoot -- bash -lc $bashCommand pcq @runnerArguments
        } finally {
            $env:WSLENV = $previousWslEnv
        }
    } else {
        & $python $runner @runnerArguments
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Product Challenge v1 failed with exit code $LASTEXITCODE."
    }
} finally {
    Pop-Location
}
