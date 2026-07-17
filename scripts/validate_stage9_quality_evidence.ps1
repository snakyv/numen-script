[CmdletBinding()]
param(
    [Parameter(Mandatory = $false)]
    [string]$Manifest = "benchmarks/corpus_v2.json",

    [Parameter(Mandatory = $false)]
    [string]$Policy = "benchmarks/policies/full_release.json",

    [Parameter(Mandatory = $false)]
    [string]$Profile = "realtime_quality",

    [Parameter(Mandatory = $false)]
    [ValidateRange(3, 20)]
    [int]$Runs = 3,

    [Parameter(Mandatory = $false)]
    [string]$RunPrefix = "stage9_release",

    [Parameter(Mandatory = $false)]
    [string]$OutputRoot = "benchmarks/runs",

    [Parameter(Mandatory = $false)]
    [string]$BaselineRoot = "benchmarks/baselines",

    [Parameter(Mandatory = $false)]
    [string]$EvidenceRoot = "benchmarks/results",

    [Parameter(Mandatory = $false)]
    [string]$ModelRevision = $env:NUMEN_MODEL_REVISION
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Description,

        [Parameter(Mandatory = $true)]
        [scriptblock]$Command
    )

    Write-Host "`n==> $Description"
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "$Description failed with exit code $LASTEXITCODE."
    }
}

function Assert-CleanGit {
    git rev-parse --is-inside-work-tree *> $null
    if ($LASTEXITCODE -ne 0) {
        throw "Stage 9 release validation requires a Git working tree."
    }
    $status = git status --porcelain
    if ($LASTEXITCODE -ne 0) {
        throw "Could not inspect Git status."
    }
    if ($status) {
        throw "Stage 9 release validation requires a clean Git working tree."
    }
}

if (-not $ModelRevision) {
    throw "Set NUMEN_MODEL_REVISION or pass -ModelRevision to pin the model identity."
}
$env:NUMEN_MODEL_REVISION = $ModelRevision

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $projectRoot
try {
    Assert-CleanGit
    if (-not (Test-Path -LiteralPath $Manifest -PathType Leaf)) {
        throw "Corpus manifest not found: $Manifest"
    }
    if (-not (Test-Path -LiteralPath $Policy -PathType Leaf)) {
        throw "Qualification policy not found: $Policy"
    }

    Invoke-Checked "Compile Python sources" {
        python -m compileall -q app tests migrations scripts
    }
    Invoke-Checked "Run Ruff" {
        python -m ruff check app tests migrations scripts
    }
    Invoke-Checked "Run pytest" {
        python -m pytest -q
    }
    Invoke-Checked "Run targeted mypy contracts" {
        python -m mypy app/evaluation/manifest.py app/evaluation/reference_schema.py app/evaluation/qualification.py app/evaluation/run_state.py app/evaluation/results.py
    }

    $validationPath = Join-Path $EvidenceRoot "$RunPrefix-corpus-validation.json"
    $qualificationPath = Join-Path $EvidenceRoot "$RunPrefix-corpus-qualification.json"
    New-Item -ItemType Directory -Path $EvidenceRoot -Force | Out-Null
    Invoke-Checked "Verify corpus hashes and contracts" {
        python main.py evaluate validate $Manifest --output $validationPath
    }
    Invoke-Checked "Qualify corpus coverage" {
        python main.py evaluate qualify $Manifest --policy $Policy --output $qualificationPath
    }

    $firstRunId = "$RunPrefix-1"
    $firstRunDirectory = Join-Path $OutputRoot $firstRunId
    if (Test-Path -LiteralPath $firstRunDirectory) {
        throw "Run directory already exists: $firstRunDirectory"
    }

    Write-Host "`n==> Intentionally interrupt a multi-sample run"
    python main.py evaluate run $Manifest --run-id $firstRunId --output-root $OutputRoot --policy $Policy --release --profile $Profile --fail-fast --stop-after-samples 1
    if ($LASTEXITCODE -eq 0) {
        throw "The intentional interruption unexpectedly completed successfully."
    }
    if (-not (Test-Path -LiteralPath (Join-Path $firstRunDirectory "run_state.json"))) {
        throw "Interrupted run did not persist run_state.json."
    }

    Invoke-Checked "Resume and complete the interrupted run" {
        python main.py evaluate run $Manifest --run-id $firstRunId --output-root $OutputRoot --policy $Policy --release --profile $Profile --fail-fast --resume
    }

    $runJsonPaths = [System.Collections.Generic.List[string]]::new()
    $runJsonPaths.Add((Join-Path $firstRunDirectory "run.json"))
    for ($index = 2; $index -le $Runs; $index++) {
        $runId = "$RunPrefix-$index"
        $runDirectory = Join-Path $OutputRoot $runId
        if (Test-Path -LiteralPath $runDirectory) {
            throw "Run directory already exists: $runDirectory"
        }
        Invoke-Checked "Run performance repeat $index of $Runs" {
            python main.py evaluate run $Manifest --run-id $runId --output-root $OutputRoot --policy $Policy --release --profile $Profile --fail-fast
        }
        $runJsonPaths.Add((Join-Path $runDirectory "run.json"))
    }

    $stabilityPath = Join-Path $EvidenceRoot "$RunPrefix-stability.json"
    $stabilityArguments = @("main.py", "evaluate", "stability") + $runJsonPaths + @("--expected-runs", "$Runs", "--output", $stabilityPath)
    Invoke-Checked "Analyze repeated-run stability" {
        python @stabilityArguments
    }

    $baselineDirectory = Join-Path $BaselineRoot $RunPrefix
    if (Test-Path -LiteralPath $baselineDirectory) {
        throw "Baseline destination already exists: $baselineDirectory"
    }
    Invoke-Checked "Promote the qualified baseline" {
        python main.py evaluate baseline $firstRunDirectory $baselineDirectory
    }
    Invoke-Checked "Verify baseline integrity" {
        python main.py evaluate verify $baselineDirectory
    }

    $evidenceZip = Join-Path $EvidenceRoot "$RunPrefix-evidence.zip"
    Invoke-Checked "Build deterministic evidence bundle" {
        python main.py evaluate bundle $firstRunDirectory $evidenceZip
    }
    Invoke-Checked "Verify evidence bundle" {
        python main.py evaluate verify $evidenceZip
    }

    $manifestObject = Get-Content -LiteralPath $Manifest -Raw -Encoding UTF8 | ConvertFrom-Json
    $referenceRelativePath = [string]$manifestObject.samples[0].reference_path
    $manifestDirectory = Split-Path -Parent (Resolve-Path -LiteralPath $Manifest)
    $referencePath = Join-Path $manifestDirectory $referenceRelativePath
    $referenceBackup = "$referencePath.stage9-validation-backup"
    Copy-Item -LiteralPath $referencePath -Destination $referenceBackup -Force
    try {
        Add-Content -LiteralPath $referencePath -Value " " -NoNewline -Encoding UTF8
        Write-Host "`n==> Confirm reference tamper rejection"
        python main.py evaluate validate $Manifest *> $null
        if ($LASTEXITCODE -eq 0) {
            throw "Tampered reference unexpectedly passed validation."
        }
    }
    finally {
        Move-Item -LiteralPath $referenceBackup -Destination $referencePath -Force
    }

    Assert-CleanGit
    $closure = @{
        schema_version = 1
        passed = $true
        manifest = $Manifest
        policy = $Policy
        run_ids = @(1..$Runs | ForEach-Object { "$RunPrefix-$_" })
        baseline = $baselineDirectory
        evidence_zip = $evidenceZip
        evidence_sha256_file = "$evidenceZip.sha256"
        completed_at_utc = [DateTime]::UtcNow.ToString("o")
    }
    $closurePath = Join-Path $EvidenceRoot "$RunPrefix-closure.json"
    $closure | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $closurePath -Encoding UTF8
    Write-Host "`nStage 9 validation PASSED."
    Write-Host "Closure verdict: $closurePath"
    Write-Host "Evidence bundle: $evidenceZip"
}
finally {
    Pop-Location
}

