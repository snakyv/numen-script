[CmdletBinding(SupportsShouldProcess = $true, ConfirmImpact = "Medium")]
param(
    [Parameter()]
    [ValidateRange(0, 100000)]
    [int]$ClipsPerSplit = 12,

    [Parameter()]
    [string]$TestCleanArchive,

    [Parameter()]
    [switch]$IncludeTestOther,

    [Parameter()]
    [string]$TestOtherArchive,

    [Parameter()]
    [switch]$IncludeAmi,

    [Parameter()]
    [ValidatePattern("^[A-Z]{2}\d{4}[a-z]$")]
    [string]$AmiMeeting = "ES2004a",

    [Parameter()]
    [string]$CommonVoiceRoot,

    [Parameter()]
    [string]$CommonVoiceRelease = "local-release",

    [Parameter()]
    [string]$CacheDirectory,

    [Parameter()]
    [ValidatePattern("^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")]
    [string]$DatasetKey = "public_seed",

    [Parameter()]
    [string]$ManifestPath = "benchmarks/corpus.public-smoke.local.json",

    [Parameter()]
    [ValidatePattern("^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")]
    [string]$CorpusId = "numen-public-seed",

    [Parameter()]
    [string]$CorpusVersion = "1.0.0-draft.1",

    [Parameter()]
    [switch]$Offline,

    [Parameter()]
    [switch]$Force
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

    throw "Python 3.12 was not found. Create .venv or add python/py to PATH."
}

function Resolve-OptionalFile {
    param(
        [Parameter()]
        [string]$Value,

        [Parameter(Mandatory = $true)]
        [string]$ProjectRoot,

        [Parameter(Mandatory = $true)]
        [string]$FileName
    )

    $candidates = @(
        (Join-Path $ProjectRoot $FileName),
        (Join-Path $ProjectRoot "downloads\$FileName")
    )
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $candidates += Join-Path $env:USERPROFILE "Downloads\$FileName"
    }

    $requestedPath = $null
    if (-not [string]::IsNullOrWhiteSpace($Value)) {
        if ([IO.Path]::IsPathRooted($Value)) {
            $requestedPath = [IO.Path]::GetFullPath($Value)
        } else {
            $requestedPath = [IO.Path]::GetFullPath(
                (Join-Path (Get-Location).Path $Value)
            )
        }
        if (Test-Path -LiteralPath $requestedPath -PathType Leaf) {
            return (Resolve-Path -LiteralPath $requestedPath).Path
        }

        if ([IO.Path]::GetFileName($requestedPath) -ine $FileName) {
            throw "Archive path does not exist: $requestedPath"
        }
    }

    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate -PathType Leaf) {
            $discovered = (Resolve-Path -LiteralPath $candidate).Path
            if ($null -ne $requestedPath) {
                $warningMessage = (
                    "Requested archive was not found at '{0}'. Using the automatically " +
                    "discovered file '{1}'. Its official checksum will be verified before use."
                ) -f $requestedPath, $discovered
                Write-Warning $warningMessage
            }
            return $discovered
        }
    }

    if ($null -ne $requestedPath) {
        $checkedPaths = @($requestedPath)
        $checkedPaths += $candidates
        $checkedPaths = $checkedPaths | Select-Object -Unique
        $newLine = "`r`n"
        $formatted = ($checkedPaths | ForEach-Object { "  - $_" }) -join $newLine
        throw (
            "Archive '$FileName' was not found. Checked:" + $newLine +
            $formatted + $newLine +
            "Pass an existing absolute path, place the archive in one of these locations, " +
            "or omit the parameter to allow an online download."
        )
    }
    return $null
}

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$helper = Join-Path $PSScriptRoot "prepare_benchmark_data.py"
if (-not (Test-Path -LiteralPath (Join-Path $projectRoot "main.py") -PathType Leaf)) {
    throw "The script is not located inside a Numen project: $projectRoot"
}
if (-not (Test-Path -LiteralPath $helper -PathType Leaf)) {
    throw "Python benchmark importer is missing: $helper"
}
if (-not $ManifestPath.ToLowerInvariant().EndsWith(".local.json")) {
    throw "ManifestPath must end with .local.json. This protects checked-in corpus manifests."
}

if ([string]::IsNullOrWhiteSpace($CacheDirectory)) {
    $localData = $env:LOCALAPPDATA
    if ([string]::IsNullOrWhiteSpace($localData)) {
        if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
            $localData = Join-Path $env:USERPROFILE "AppData\Local"
        } elseif (-not [string]::IsNullOrWhiteSpace($HOME)) {
            $localData = Join-Path $HOME ".cache"
        } else {
            throw (
                "Could not determine a safe per-user cache directory. " +
                "Pass -CacheDirectory explicitly."
            )
        }
    }
    $CacheDirectory = Join-Path $localData "Numen\benchmark-cache"
}

$cleanArchive = Resolve-OptionalFile `
    -Value $TestCleanArchive `
    -ProjectRoot $projectRoot `
    -FileName "test-clean.tar.gz"

$otherArchive = $null
if ($IncludeTestOther) {
    $otherArchive = Resolve-OptionalFile `
        -Value $TestOtherArchive `
        -ProjectRoot $projectRoot `
        -FileName "test-other.tar.gz"
} elseif (-not [string]::IsNullOrWhiteSpace($TestOtherArchive)) {
    throw "-TestOtherArchive requires -IncludeTestOther."
}

if (-not [string]::IsNullOrWhiteSpace($CommonVoiceRoot)) {
    $CommonVoiceRoot = (Resolve-Path -LiteralPath $CommonVoiceRoot -ErrorAction Stop).Path
    if (-not (Test-Path -LiteralPath $CommonVoiceRoot -PathType Container)) {
        throw "CommonVoiceRoot is not a directory: $CommonVoiceRoot"
    }
}

$pythonCommand = Resolve-PythonCommand -ProjectRoot $projectRoot
$versionArguments = @($pythonCommand.PrefixArguments) + @(
    "-c",
    "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
)
$versionOutput = & $pythonCommand.Executable @versionArguments
if ($LASTEXITCODE -ne 0) {
    throw "Could not start Python: $($pythonCommand.Executable)"
}
$versionParts = $versionOutput.Trim().Split(".")
if ([int]$versionParts[0] -lt 3 -or `
    ([int]$versionParts[0] -eq 3 -and [int]$versionParts[1] -lt 12)) {
    throw "Python 3.12 or newer is required; found $versionOutput."
}

$importArguments = @(
    $helper,
    "--project-root", $projectRoot,
    "--cache-dir", $CacheDirectory,
    "--manifest", $ManifestPath,
    "--dataset-key", $DatasetKey,
    "--corpus-id", $CorpusId,
    "--corpus-version", $CorpusVersion,
    "--clips-per-split", $ClipsPerSplit.ToString(),
    "--ami-meeting", $AmiMeeting,
    "--common-voice-release", $CommonVoiceRelease
)
if ($null -ne $cleanArchive) {
    $importArguments += @("--test-clean-archive", $cleanArchive)
}
if ($IncludeTestOther) {
    $importArguments += "--include-test-other"
}
if ($null -ne $otherArchive) {
    $importArguments += @("--test-other-archive", $otherArchive)
}
if ($IncludeAmi) {
    $importArguments += "--include-ami"
}
if (-not [string]::IsNullOrWhiteSpace($CommonVoiceRoot)) {
    $importArguments += @("--common-voice-root", $CommonVoiceRoot)
}
if ($Offline) {
    $importArguments += "--offline"
}
if ($Force) {
    $importArguments += "--force"
}

$description = "prepare '$DatasetKey' public benchmark draft"
if (-not $PSCmdlet.ShouldProcess($projectRoot, $description)) {
    return
}

Write-Host "Numen public benchmark importer" -ForegroundColor Cyan
Write-Host "Project:       $projectRoot"
Write-Host "Cache:         $CacheDirectory"
Write-Host "Manifest:      $ManifestPath"
Write-Host "Dataset key:   $DatasetKey"
Write-Host "Clips/split:   $ClipsPerSplit"
Write-Host "Libri archive: $(if ($null -eq $cleanArchive) { 'download from OpenSLR' } else { $cleanArchive })"
Write-Host "Test-other:    $IncludeTestOther"
Write-Host "AMI:           $IncludeAmi"
Write-Host "Common Voice:  $(if ([string]::IsNullOrWhiteSpace($CommonVoiceRoot)) { 'not provided' } else { $CommonVoiceRoot })"
Write-Host ""

Push-Location $projectRoot
try {
    $pythonArguments = @($pythonCommand.PrefixArguments) + $importArguments
    & $pythonCommand.Executable @pythonArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Benchmark import failed with exit code $LASTEXITCODE. Existing project data was not replaced."
    }
} finally {
    Pop-Location
}

Write-Host ""
Write-Host "Next validation command:" -ForegroundColor Green
Write-Host "python main.py evaluate validate `"$ManifestPath`" --output `"benchmarks/results/$DatasetKey-validation.json`""