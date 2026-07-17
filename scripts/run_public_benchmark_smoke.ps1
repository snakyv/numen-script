[CmdletBinding(SupportsShouldProcess = $true, ConfirmImpact = "Medium")]
param(
    [Parameter()]
    [string]$Manifest = "benchmarks/corpus.public-smoke.local.json",

    [Parameter()]
    [string]$Policy = "benchmarks/policies/core_text.json",

    [Parameter()]
    [ValidateSet("calibration", "validation", "test")]
    [string]$Split = "validation",

    [Parameter()]
    [ValidateSet("auto", "max_quality", "balanced", "realtime_quality", "balanced_batch", "long_cpu", "draft")]
    [string]$Profile = "draft",

    [Parameter()]
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$Device = "auto",

    [Parameter()]
    [string]$ComputeType,

    [Parameter()]
    [string]$RunId,

    [Parameter()]
    [string]$OutputRoot = "benchmarks/runs",

    [Parameter()]
    [string]$ResultsRoot = "benchmarks/results",

    [Parameter()]
    [switch]$OpenReport
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

function Resolve-PythonCommand {
    param(
        [Parameter(Mandatory = $true)]
        [string]$ProjectRoot
    )

    $venvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $venvPython -PathType Leaf) {
        return [pscustomobject]@{
            Executable = $venvPython
            PrefixArguments = @()
        }
    }

    $python = Get-Command python -ErrorAction SilentlyContinue
    if ($null -ne $python) {
        return [pscustomobject]@{
            Executable = $python.Source
            PrefixArguments = @()
        }
    }

    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($null -ne $launcher) {
        return [pscustomobject]@{
            Executable = $launcher.Source
            PrefixArguments = @("-3.12")
        }
    }

    throw "Python 3.12 was not found. Activate .venv or add python/py to PATH."
}

function Resolve-ProjectPath {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Value,

        [Parameter(Mandatory = $true)]
        [string]$ProjectRoot
    )

    if ([IO.Path]::IsPathRooted($Value)) {
        return [IO.Path]::GetFullPath($Value)
    }
    return [IO.Path]::GetFullPath((Join-Path $ProjectRoot $Value))
}

function Resolve-RequiredFile {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Value,

        [Parameter(Mandatory = $true)]
        [string]$ProjectRoot,

        [Parameter(Mandatory = $true)]
        [string]$Description
    )

    $resolved = Resolve-ProjectPath -Value $Value -ProjectRoot $ProjectRoot
    if (-not (Test-Path -LiteralPath $resolved -PathType Leaf)) {
        throw "$Description was not found: $resolved"
    }
    return (Resolve-Path -LiteralPath $resolved).Path
}

function Invoke-CheckedPython {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Description,

        [Parameter(Mandatory = $true)]
        [string[]]$Arguments
    )

    Write-Host ""
    Write-Host "==> $Description" -ForegroundColor Cyan
    $allArguments = @($script:PythonCommand.PrefixArguments) + $Arguments
    & $script:PythonCommand.Executable @allArguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Description failed with exit code $LASTEXITCODE."
    }
}

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not (Test-Path -LiteralPath (Join-Path $projectRoot "main.py") -PathType Leaf)) {
    throw "This script is not inside a Numen project: $projectRoot"
}

$manifestPath = Resolve-RequiredFile `
    -Value $Manifest `
    -ProjectRoot $projectRoot `
    -Description "Corpus manifest"
$policyPath = Resolve-RequiredFile `
    -Value $Policy `
    -ProjectRoot $projectRoot `
    -Description "Qualification policy"
$outputRootPath = Resolve-ProjectPath -Value $OutputRoot -ProjectRoot $projectRoot
$resultsRootPath = Resolve-ProjectPath -Value $ResultsRoot -ProjectRoot $projectRoot

if ([string]::IsNullOrWhiteSpace($RunId)) {
    $RunId = "public-seed-$Split-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
}
if ($RunId -notmatch "^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$") {
    throw "RunId must contain only letters, digits, dots, underscores, and hyphens."
}

$runDirectory = Join-Path $outputRootPath $RunId
if (Test-Path -LiteralPath $runDirectory) {
    throw "Run directory already exists. Choose a new -RunId: $runDirectory"
}

$script:PythonCommand = Resolve-PythonCommand -ProjectRoot $projectRoot
$ffmpeg = Get-Command ffmpeg -ErrorAction SilentlyContinue
$ffprobe = Get-Command ffprobe -ErrorAction SilentlyContinue
if ($null -eq $ffmpeg -or $null -eq $ffprobe) {
    throw "ffmpeg and ffprobe must both be available in PATH."
}

$versionArguments = @($script:PythonCommand.PrefixArguments) + @(
    "-c",
    "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
)
$pythonVersion = & $script:PythonCommand.Executable @versionArguments
if ($LASTEXITCODE -ne 0) {
    throw "Could not start Python: $($script:PythonCommand.Executable)"
}
$versionParts = $pythonVersion.Trim().Split(".")
if ([int]$versionParts[0] -lt 3 -or `
    ([int]$versionParts[0] -eq 3 -and [int]$versionParts[1] -lt 12)) {
    throw "Python 3.12 or newer is required; found $pythonVersion."
}

$importArguments = @($script:PythonCommand.PrefixArguments) + @(
    "-c",
    "import faster_whisper; print('faster-whisper OK')"
)
& $script:PythonCommand.Executable @importArguments
if ($LASTEXITCODE -ne 0) {
    throw "faster-whisper is unavailable. Run: python -m pip install -r requirements.txt"
}

Write-Host ""
Write-Host "Numen public benchmark smoke run" -ForegroundColor Green
Write-Host "Project:   $projectRoot"
Write-Host "Manifest:  $manifestPath"
Write-Host "Policy:    $policyPath"
Write-Host "Split:     $Split"
Write-Host "Profile:   $Profile"
Write-Host "Device:    $Device"
Write-Host "Run ID:    $RunId"
Write-Host "Output:    $runDirectory"

if (-not $PSCmdlet.ShouldProcess($runDirectory, "validate the corpus and run ASR benchmark")) {
    return
}

New-Item -ItemType Directory -Path $outputRootPath -Force | Out-Null
New-Item -ItemType Directory -Path $resultsRootPath -Force | Out-Null
$validationPath = Join-Path $resultsRootPath "$RunId-corpus-validation.json"

Push-Location $projectRoot
try {
    Invoke-CheckedPython `
        -Description "Validate corpus integrity" `
        -Arguments @(
            "main.py",
            "evaluate",
            "validate",
            $manifestPath,
            "--output",
            $validationPath
        )

    $runArguments = @(
        "main.py",
        "evaluate",
        "run",
        $manifestPath,
        "--run-id",
        $RunId,
        "--output-root",
        $outputRootPath,
        "--policy",
        $policyPath,
        "--profile",
        $Profile,
        "--split",
        $Split,
        "--device",
        $Device,
        "--fail-fast"
    )
    if (-not [string]::IsNullOrWhiteSpace($ComputeType)) {
        $runArguments += @("--compute-type", $ComputeType)
    }
    Invoke-CheckedPython `
        -Description "Run transcription benchmark" `
        -Arguments $runArguments

    Invoke-CheckedPython `
        -Description "Verify run artifact integrity" `
        -Arguments @(
            "main.py",
            "evaluate",
            "verify",
            $runDirectory
        )
}
finally {
    Pop-Location
}

$reportPath = Join-Path $runDirectory "report.md"
Write-Host ""
Write-Host "Benchmark completed successfully." -ForegroundColor Green
Write-Host "Validation: $validationPath"
Write-Host "Run:        $runDirectory"
Write-Host "Report:     $reportPath"

if ($OpenReport -and (Test-Path -LiteralPath $reportPath -PathType Leaf)) {
    Invoke-Item -LiteralPath $reportPath
}
