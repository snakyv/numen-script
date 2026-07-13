param(
    [string]$Manifest = "benchmarks/corpus.json",
    [string]$RunId = "stage_timeline_test",
    [string]$Profile = "realtime_quality"
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$script:PythonExecutable = (Get-Command python -ErrorAction Stop).Source

function Invoke-Python {
    param([Parameter(Mandatory)][string[]]$Arguments)

    # Windows PowerShell 5.1 can convert native stderr lines into
    # NativeCommandError records. Python logging commonly writes INFO lines
    # to stderr, so ErrorActionPreference=Stop must not terminate the script
    # before the process exit code is checked.
    $previousPreference = $ErrorActionPreference
    $exitCode = 1

    try {
        $ErrorActionPreference = "Continue"
        & $script:PythonExecutable @Arguments
        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousPreference
    }

    if ($exitCode -ne 0) {
        throw "Python command failed with exit code ${exitCode}: python $($Arguments -join ' ')"
    }
}

function Invoke-PythonLogged {
    param(
        [Parameter(Mandatory)][string]$LogPath,
        [Parameter(Mandatory)][string[]]$Arguments
    )

    $previousPreference = $ErrorActionPreference
    $exitCode = 1

    try {
        $ErrorActionPreference = "Continue"

        & $script:PythonExecutable @Arguments 2>&1 |
            ForEach-Object {
                if ($_ -is [System.Management.Automation.ErrorRecord]) {
                    $_.Exception.Message
                }
                else {
                    [string]$_
                }
            } |
            Tee-Object -FilePath $LogPath

        $exitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousPreference
    }

    if ($exitCode -ne 0) {
        throw "Python command failed with exit code ${exitCode}: python $($Arguments -join ' ')"
    }
}

if (-not (Test-Path "main.py")) {
    throw "Run this script from the project root next to main.py."
}
if (-not (Test-Path $Manifest)) {
    throw "Corpus manifest not found: $Manifest"
}

Write-Host "[1/6] Static and regression checks" -ForegroundColor Cyan
Invoke-Python -Arguments @("-m", "compileall", "-q", "app", "tests", "migrations")
Invoke-Python -Arguments @("-m", "ruff", "check", "app", "tests")
Invoke-Python -Arguments @("-m", "pytest", "-q")

$manifestPath = (Resolve-Path $Manifest).Path
$manifestDirectory = Split-Path $manifestPath -Parent
$corpus = Get-Content $manifestPath -Raw | ConvertFrom-Json
$sample = @($corpus.samples)[0]
if ($null -eq $sample) {
    throw "Corpus manifest contains no samples."
}

$audioPath = [System.IO.Path]::GetFullPath(
    (Join-Path $manifestDirectory ([string]$sample.audio_path))
)
if (-not (Test-Path $audioPath)) {
    throw "Benchmark audio not found: $audioPath"
}

$runRoot = Join-Path "benchmarks/runs" $RunId
$firstLog = "stage_timeline_first_run.log"
$secondLog = "stage_timeline_reuse_run.log"
$bundle = "stage_timeline_validation_results.zip"

Remove-Item $runRoot -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item $firstLog, $secondLog, $bundle -Force -ErrorAction SilentlyContinue

Write-Host "[2/6] Fresh Quality Lab production run" -ForegroundColor Cyan
Invoke-PythonLogged -LogPath $firstLog -Arguments @(
    "main.py",
    "evaluate",
    "run",
    $manifestPath,
    "--run-id",
    $RunId,
    "--output-root",
    "benchmarks/runs",
    "--profile",
    $Profile,
    "--fail-fast"
)

$sampleRoot = Get-ChildItem (Join-Path $runRoot "samples") -Directory |
    Select-Object -First 1
if ($null -eq $sampleRoot) {
    throw "Quality Lab sample output was not created."
}
$pipelineRoot = Join-Path $sampleRoot.FullName "pipeline_output"
$jobDir = Get-ChildItem $pipelineRoot -Directory |
    Sort-Object LastWriteTime -Descending |
    Select-Object -First 1
if ($null -eq $jobDir) {
    throw "Pipeline output directory was not created."
}

$firstManifest = Join-Path $jobDir.FullName "pipeline_manifest.first.json"
Copy-Item (Join-Path $jobDir.FullName "pipeline_manifest.json") $firstManifest -Force

Write-Host "[3/6] Validate timeline-safe subtitle artifacts" -ForegroundColor Cyan
$env:STAGE7_JOB_DIR = $jobDir.FullName
@'
from __future__ import annotations

import json
import os
import re
from pathlib import Path

root = Path(os.environ["STAGE7_JOB_DIR"])
subtitle_path = root / "subtitle_cues.json"
srt_path = next(root.glob("*.srt"), None)
vtt_path = next(root.glob("*.vtt"), None)

if not subtitle_path.is_file():
    raise SystemExit("subtitle_cues.json is missing")
if srt_path is None or vtt_path is None:
    raise SystemExit("SRT or VTT export is missing")

payload = json.loads(subtitle_path.read_text(encoding="utf-8"))
policy = payload["policy"]
report = payload["report"]
cues = payload["cues"]

previous_end = 0.0
for cue in cues:
    start = float(cue["start"])
    end = float(cue["end"])
    if start + 1e-9 < previous_end:
        raise SystemExit(f"overlap before cue {cue['index']}")
    if end <= start:
        raise SystemExit(f"invalid interval at cue {cue['index']}")
    if end - start > float(policy["max_duration_seconds"]) + 1e-6:
        raise SystemExit(f"duration limit exceeded at cue {cue['index']}")
    if int(cue["word_count"]) > int(policy["max_words"]):
        raise SystemExit(f"word limit exceeded at cue {cue['index']}")
    if int(cue["character_count"]) > int(policy["max_characters"]):
        raise SystemExit(f"character limit exceeded at cue {cue['index']}")
    previous_end = end

if report["source_token_count"] != report["cue_token_count"]:
    raise SystemExit("spoken token sequence changed")
if report["warnings"]:
    raise SystemExit(f"subtitle warnings: {report['warnings']}")

stamp_re = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)")

def seconds(value: str) -> float:
    match = stamp_re.fullmatch(value.strip())
    if match is None:
        raise ValueError(value)
    hours, minutes, secs, millis = map(int, match.groups())
    return hours * 3600 + minutes * 60 + secs + millis / 1000

srt_intervals = []
for line in srt_path.read_text(encoding="utf-8").splitlines():
    if " --> " in line:
        start, end = line.split(" --> ", 1)
        srt_intervals.append((seconds(start), seconds(end)))

if len(srt_intervals) != len(cues):
    raise SystemExit("SRT cue count differs from subtitle_cues.json")
for previous, current in zip(srt_intervals, srt_intervals[1:]):
    if previous[1] > current[0] + 0.001:
        raise SystemExit("SRT contains overlapping cues")

vtt_intervals = []
for line in vtt_path.read_text(encoding="utf-8").splitlines():
    if " --> " in line:
        start, end = line.split(" --> ", 1)
        vtt_intervals.append((seconds(start), seconds(end)))
if vtt_intervals != srt_intervals:
    raise SystemExit("VTT timeline differs from SRT timeline")

print("Timeline validation: PASSED")
print(f"Readable segments: {report['source_segment_count']}")
print(f"Subtitle cues: {report['cue_count']}")
print(f"Overlap repairs: {report['overlap_repairs']}")
print(f"Max cue duration: {report['max_cue_duration_seconds']}")
print(f"Max cue words: {report['max_cue_words']}")
print(f"Max cue characters: {report['max_cue_characters']}")
'@ | python -
if ($LASTEXITCODE -ne 0) {
    throw "Timeline validation failed."
}

Write-Host "[4/6] Real selective-reuse run" -ForegroundColor Cyan
$transcribeArguments = @(
    "main.py",
    "transcribe",
    $audioPath,
    "--profile",
    $Profile,
    "--output-dir",
    $pipelineRoot
)
$languageProperty = $sample.PSObject.Properties["language"]
if (
    $null -ne $languageProperty -and
    -not [string]::IsNullOrWhiteSpace([string]$languageProperty.Value)
) {
    $transcribeArguments += @(
        "--language",
        [string]$languageProperty.Value
    )
}
Invoke-PythonLogged -LogPath $secondLog -Arguments $transcribeArguments

$secondManifest = Join-Path $jobDir.FullName "pipeline_manifest.second.json"
Copy-Item (Join-Path $jobDir.FullName "pipeline_manifest.json") $secondManifest -Force

Write-Host "[5/6] Validate real stage reuse" -ForegroundColor Cyan
$env:STAGE7_JOB_DIR = $jobDir.FullName
$env:STAGE7_REUSE_LOG = (Resolve-Path $secondLog).Path
@'
from __future__ import annotations

import json
import os
from pathlib import Path

root = Path(os.environ["STAGE7_JOB_DIR"])
manifest = json.loads((root / "pipeline_manifest.json").read_text(encoding="utf-8"))
log_text = Path(os.environ["STAGE7_REUSE_LOG"]).read_text(encoding="utf-8", errors="replace")
repair = manifest.get("stages", {}).get("repair", {})

if manifest.get("status") != "completed":
    raise SystemExit(f"pipeline status is {manifest.get('status')!r}")
if int(manifest.get("run_sequence", 0)) < 2:
    raise SystemExit("pipeline manifest was not reused for a second run")
if repair.get("reused") is not True:
    raise SystemExit(f"repair stage was not reused: {repair}")
if int(repair.get("reuse_count", 0)) < 1:
    raise SystemExit("repair reuse_count was not incremented")

import re

for forbidden in ("Загрузка модели", "Loading model"):
    if forbidden in log_text:
        raise SystemExit(f"expensive ASR appears to have rerun: {forbidden}")
if re.search(r"Chunk \d+/\d+", log_text):
    raise SystemExit("expensive ASR chunk loop appears to have rerun")

print("Selective reuse: PASSED")
print(f"Run sequence: {manifest['run_sequence']}")
print(f"Repair reused: {repair['reused']}")
print(f"Repair reuse count: {repair['reuse_count']}")
'@ | python -
if ($LASTEXITCODE -ne 0) {
    throw "Selective reuse validation failed."
}

Write-Host "[6/6] Package validation evidence" -ForegroundColor Cyan
$staging = ".stage7_timeline_validation_bundle"
Remove-Item $staging -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Path $staging -Force | Out-Null

Copy-Item $firstLog, $secondLog -Destination $staging -Force
Copy-Item $firstManifest, $secondManifest -Destination $staging -Force

$evidenceFiles = @(
    "pipeline_manifest.json",
    "subtitle_cues.json",
    "artifact_lineage.json",
    "assembled_transcript.json",
    "final_transcript.json",
    "repair_report.json",
    "segmentation_report.json"
)
foreach ($name in $evidenceFiles) {
    $source = Join-Path $jobDir.FullName $name
    if (Test-Path $source) {
        Copy-Item $source -Destination $staging -Force
    }
}

Get-ChildItem $jobDir.FullName -File |
    Where-Object { $_.Extension -in @(".srt", ".vtt", ".txt", ".json") } |
    Where-Object { $_.Length -lt 5MB } |
    ForEach-Object { Copy-Item $_.FullName -Destination $staging -Force }

foreach ($name in @("aggregate.json", "run.json", "report.md", "environment.json")) {
    $source = Join-Path $runRoot $name
    if (Test-Path $source) {
        Copy-Item $source -Destination $staging -Force
    }
}

Compress-Archive -Path "$staging\*" -DestinationPath $bundle -Force
Remove-Item $staging -Recurse -Force
Remove-Item Env:STAGE7_JOB_DIR -ErrorAction SilentlyContinue
Remove-Item Env:STAGE7_REUSE_LOG -ErrorAction SilentlyContinue

Write-Host "" 
Write-Host "Stage timeline validation completed successfully." -ForegroundColor Green
Write-Host "Send this file: $bundle" -ForegroundColor Green
Get-FileHash $bundle -Algorithm SHA256
