from __future__ import annotations

import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from app.asr.model_source import is_immutable_model_revision
from app.evaluation.manifest import load_corpus_manifest
from app.evaluation.pcq_contract import (
    PCQ_POLICY_ID,
    PCQ_POLICY_PROFILE,
    PCQ_V2_POLICY_ID,
    PCQ_V2_POLICY_PROFILE,
    verify_pcq_contract,
)
from app.evaluation.qualification import load_qualification_policy, qualify_corpus
from app.evaluation.validation import validate_corpus_manifest
from app.storage.manifest import now_utc_iso

_VERSION_RE = re.compile(r"\d+")


@dataclass(frozen=True, slots=True)
class PCQDoctorCheck:
    name: str
    status: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PCQDoctorReport:
    passed: bool
    mode: str
    generated_at_utc: str
    corpus: str
    policy: str
    checks: tuple[PCQDoctorCheck, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "passed": self.passed,
            "mode": self.mode,
            "generated_at_utc": self.generated_at_utc,
            "corpus": self.corpus,
            "policy": self.policy,
            "summary": {
                status: sum(check.status == status for check in self.checks)
                for status in ("passed", "warning", "failed")
            },
            "checks": [check.to_dict() for check in self.checks],
        }


def _version_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in _VERSION_RE.findall(value)[:3])


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _command_details(name: str) -> tuple[str | None, str | None]:
    executable = shutil.which(name)
    if executable is None:
        return None, None
    try:
        result = subprocess.run(
            [executable, "-version"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return executable, None
    first_line = (result.stdout or result.stderr or "").splitlines()
    return executable, (first_line[0].strip() if first_line else None)


def _git_details(root: Path) -> tuple[str | None, bool | None, str | None]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            encoding="ascii",
            errors="replace",
            timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            check=True,
            capture_output=True,
            text=False,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        return None, None, f"{type(exc).__name__}: {exc}"
    return commit or None, bool(status.strip()), None


def _relaxable_status(condition: bool, *, release_mode: bool) -> str:
    if condition:
        return "passed"
    return "failed" if release_mode else "warning"


def run_pcq_doctor(
    corpus_path: Path | str,
    *,
    policy_path: Path | str = PCQ_POLICY_PROFILE,
    hardware_label: str | None = None,
    release_mode: bool = True,
    project_root: Path | str | None = None,
    environ: Mapping[str, str] | None = None,
) -> PCQDoctorReport:
    root = (
        Path(project_root).expanduser().resolve()
        if project_root is not None
        else Path(__file__).resolve().parents[2]
    )
    corpus = Path(corpus_path).expanduser()
    if not corpus.is_absolute():
        corpus = root / corpus
    corpus = corpus.resolve()
    environment = dict(os.environ if environ is None else environ)
    checks: list[PCQDoctorCheck] = []

    python_ok = sys.version_info >= (3, 12)
    checks.append(
        PCQDoctorCheck(
            "python",
            "passed" if python_ok else "failed",
            f"Python {sys.version.split()[0]} detected; PCQ requires Python 3.12 or newer.",
            {"executable": sys.executable},
        )
    )
    for executable_name in ("ffmpeg", "ffprobe"):
        executable, version = _command_details(executable_name)
        checks.append(
            PCQDoctorCheck(
                executable_name,
                "passed" if executable and version else "failed",
                (
                    f"{version}"
                    if executable and version
                    else f"{executable_name} is missing or could not be executed."
                ),
                {"executable": executable},
            )
        )

    meeteval_version = _package_version("meeteval")
    meeteval_ok = meeteval_version == "0.4.3"
    meeteval_hint = (
        " Install and run the evaluation environment in WSL2/Linux; MeetEval 0.4.3 "
        "requires a native build toolchain and is intentionally fail-closed on Windows."
        if os.name == "nt" and not meeteval_ok
        else " Install requirements-evaluation.txt in the active environment."
    )
    checks.append(
        PCQDoctorCheck(
            "meeteval",
            _relaxable_status(meeteval_ok, release_mode=release_mode),
            (
                "MeetEval 0.4.3 is available."
                if meeteval_ok
                else f"MeetEval 0.4.3 is required; found {meeteval_version or 'not installed'}."
                + meeteval_hint
            ),
            {"version": meeteval_version},
        )
    )
    metrics_version = _package_version("pyannote.metrics")
    metrics_tuple = _version_tuple(metrics_version or "")
    metrics_ok = bool(metrics_tuple) and (4,) <= metrics_tuple < (5,)
    checks.append(
        PCQDoctorCheck(
            "pyannote_metrics",
            _relaxable_status(metrics_ok, release_mode=release_mode),
            (
                f"pyannote.metrics {metrics_version} is available."
                if metrics_ok
                else "pyannote.metrics >=4,<5 is required for standard DER/JER scoring."
            ),
            {"version": metrics_version},
        )
    )
    audio_version = _package_version("pyannote.audio")
    audio_tuple = _version_tuple(audio_version or "")
    audio_ok = bool(audio_tuple) and audio_tuple >= (4,)
    checks.append(
        PCQDoctorCheck(
            "pyannote_audio",
            _relaxable_status(audio_ok, release_mode=release_mode),
            (
                f"pyannote.audio {audio_version} is available."
                if audio_ok
                else "pyannote.audio >=4 is required to produce speaker hypotheses."
            ),
            {"version": audio_version},
        )
    )

    hf_token_present = bool(environment.get("HF_TOKEN", "").strip())
    checks.append(
        PCQDoctorCheck(
            "hf_token",
            _relaxable_status(hf_token_present, release_mode=release_mode),
            (
                "HF_TOKEN is configured (value is intentionally not displayed)."
                if hf_token_present
                else "HF_TOKEN is missing; diarization cannot produce release evidence."
            ),
            {"configured": hf_token_present},
        )
    )
    model_path_value = environment.get("NUMEN_MODEL_PATH", "").strip()
    model_path_candidate = Path(model_path_value).expanduser() if model_path_value else None
    model_path_is_symlink = bool(model_path_candidate and model_path_candidate.is_symlink())
    model_path = None if model_path_candidate is None else model_path_candidate.resolve()
    model_path_ok = model_path is None or (model_path.is_dir() and not model_path_is_symlink)
    revision = (
        environment.get("NUMEN_MODEL_REVISION", "").strip()
        or environment.get("HF_MODEL_REVISION", "").strip()
    )
    revision_ok = is_immutable_model_revision(revision, local_model=model_path is not None)
    checks.append(
        PCQDoctorCheck(
            "model_revision",
            _relaxable_status(revision_ok, release_mode=release_mode),
            (
                f"Model revision is pinned as {revision!r}."
                if revision_ok
                else (
                    "Set NUMEN_MODEL_REVISION to the exact 40-character Hugging Face commit. "
                    "For a content-addressed NUMEN_MODEL_PATH, use a non-mutable revision label."
                )
            ),
            {"revision": revision or None},
        )
    )
    checks.append(
        PCQDoctorCheck(
            "model_path",
            _relaxable_status(model_path_ok, release_mode=release_mode),
            (
                "NUMEN_MODEL_PATH is not set; model bytes will be resolved by the pinned revision."
                if model_path is None
                else (
                    f"Pinned local model directory exists: {model_path}."
                    if model_path_ok
                    else f"NUMEN_MODEL_PATH is missing, a symlink, or not a directory: {model_path}."
                )
            ),
            {"path": None if model_path is None else str(model_path)},
        )
    )

    hardware_ok = bool(hardware_label and hardware_label.strip())
    checks.append(
        PCQDoctorCheck(
            "hardware_label",
            _relaxable_status(hardware_ok, release_mode=release_mode),
            (
                f"Hardware label: {hardware_label.strip()!r}."
                if hardware_ok
                else "A stable --hardware-label is required for comparable performance evidence."
            ),
            {"hardware_label": hardware_label.strip() if hardware_ok else None},
        )
    )

    commit, dirty, git_error = _git_details(root)
    git_ok = bool(commit) and dirty is False
    checks.append(
        PCQDoctorCheck(
            "git_source",
            _relaxable_status(git_ok, release_mode=release_mode),
            (
                f"Git source is clean at {commit}."
                if git_ok
                else "Git source is dirty or unavailable; commit the tested code before a release run."
            ),
            {"commit": commit, "dirty": dirty, "error": git_error},
        )
    )

    requested_version = "v2" if Path(str(policy_path)).stem == PCQ_V2_POLICY_PROFILE else "v1"
    expected_policy_id = PCQ_V2_POLICY_ID if requested_version == "v2" else PCQ_POLICY_ID
    expected_policy_profile = (
        PCQ_V2_POLICY_PROFILE if requested_version == "v2" else PCQ_POLICY_PROFILE
    )
    contract = verify_pcq_contract(root, version=requested_version)
    checks.append(
        PCQDoctorCheck(
            "pcq_integrity_contract",
            "passed" if contract["valid"] else "failed",
            (
                "PCQ policy and governance artifacts match the trusted lock."
                if contract["valid"]
                else "PCQ policy/governance integrity verification failed."
            ),
            contract,
        )
    )

    policy = None
    try:
        policy = load_qualification_policy(policy_path)
        policy_ok = (
            policy.policy_id == expected_policy_id
            and policy.profile == expected_policy_profile
            and policy.release
        )
        threshold_contract_ready = requested_version != "v2" or (
            policy.metadata.get("threshold_status") == "approved"
            and isinstance(policy.metadata.get("threshold_approval_sha256"), str)
            and bool(re.fullmatch(r"[0-9a-f]{64}", policy.metadata["threshold_approval_sha256"]))
        )
        policy_ready = policy_ok and threshold_contract_ready
        if policy_ok and not threshold_contract_ready:
            policy_message = (
                "PCQ-v2 absolute thresholds are provisional; approve them from product SLO and "
                "calibration evidence before a release run."
            )
        else:
            policy_message = (
                f"Trusted {expected_policy_profile} release policy loaded."
                if policy_ready
                else f"PCQ doctor requires the trusted {expected_policy_profile} release policy."
            )
    except Exception as exc:
        policy_ok = False
        policy_ready = False
        threshold_contract_ready = False
        policy_message = f"Could not load trusted PCQ policy: {type(exc).__name__}: {exc}"
    checks.append(
        PCQDoctorCheck(
            "qualification_policy",
            _relaxable_status(policy_ready, release_mode=release_mode),
            policy_message,
            {
                "policy_id": None if policy is None else policy.policy_id,
                "profile": None if policy is None else policy.profile,
                "identity": None if policy is None else policy.identity,
                "threshold_contract_ready": threshold_contract_ready,
            },
        )
    )

    manifest = None
    validation = None
    try:
        manifest = load_corpus_manifest(corpus)
        validation = validate_corpus_manifest(manifest, corpus)
        corpus_ok = validation.valid
        corpus_message = (
            "Corpus bytes, references, governance files, and declared identity are valid."
            if corpus_ok
            else f"Corpus validation has {len(validation.errors)} blocking error(s)."
        )
        corpus_details: dict[str, Any] = {
            "corpus_id": manifest.corpus_id,
            "corpus_version": manifest.corpus_version,
            "state": manifest.state.value,
            "computed_identity": manifest.identity,
            "declared_identity": manifest.declared_identity,
            "error_codes": [issue.code for issue in validation.errors],
        }
    except Exception as exc:
        corpus_ok = False
        corpus_message = f"Could not validate corpus: {type(exc).__name__}: {exc}"
        corpus_details = {"error": f"{type(exc).__name__}: {exc}"}
    checks.append(
        PCQDoctorCheck(
            "corpus_integrity",
            "passed" if corpus_ok else "failed",
            corpus_message,
            corpus_details,
        )
    )

    if manifest is not None and validation is not None and policy is not None and policy_ok:
        try:
            qualification = qualify_corpus(manifest, corpus, policy)
            qualified = qualification.release_eligible
            qualification_details = {
                "release_eligible": qualified,
                "issue_count": len(qualification.issues),
                "issues": list(qualification.issues),
            }
            qualification_message = (
                f"Corpus satisfies the {expected_policy_profile} release qualification contract."
                if qualified
                else f"Corpus is not release-qualified ({len(qualification.issues)} blocker(s))."
            )
        except Exception as exc:
            qualified = False
            qualification_details = {"error": f"{type(exc).__name__}: {exc}"}
            qualification_message = f"Corpus qualification failed: {type(exc).__name__}: {exc}"
    else:
        qualified = False
        qualification_details = {"skipped": True}
        qualification_message = "Corpus qualification was skipped because an integrity prerequisite failed."
    checks.append(
        PCQDoctorCheck(
            "corpus_qualification",
            _relaxable_status(qualified, release_mode=release_mode),
            qualification_message,
            qualification_details,
        )
    )

    passed = not any(check.status == "failed" for check in checks)
    return PCQDoctorReport(
        passed=passed,
        mode="release" if release_mode else "development",
        generated_at_utc=now_utc_iso(),
        corpus=str(corpus),
        policy=str(policy_path),
        checks=tuple(checks),
    )


__all__ = ["PCQDoctorCheck", "PCQDoctorReport", "run_pcq_doctor"]
