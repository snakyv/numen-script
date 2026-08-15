from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from app.evaluation.pcq_contract import PCQ_LOCK_SHA256, verify_pcq_contract
from app.evaluation.qualification import (
    BUILTIN_POLICY_DIRECTORY,
    QualificationPolicy,
    QualificationPolicyError,
    load_builtin_qualification_policies,
    load_qualification_policy,
    resolve_qualification_policy_path,
)
from app.ui.cli import main

EXPECTED_POLICY_NAMES = {
    "alignment_quality",
    "boundary_safety",
    "core_text",
    "diarization_quality",
    "exploratory",
    "full_release",
    "multi_speaker_quality",
    "product_challenge_v1",
    "product_challenge_v2",
    "repair_safety",
    "silence_safety",
}

PCQ_CONTRACT_FILES = (
    Path("PCQ_V1_LOCK.json"),
    Path("ANNOTATION_GUIDE.md"),
    Path("NORMALIZATION_V1.json"),
    Path("DATA_GOVERNANCE_TEMPLATE.json"),
    Path("policies/product_challenge_v1.json"),
)

REQUIRED_LF_ATTRIBUTES = (
    ".gitattributes",
    ".gitignore",
    "*.py",
    "*.pyi",
    "*.json",
    "*.md",
    "*.toml",
    "*.ini",
    "*.mako",
    "*.html",
    "*.css",
    "*.js",
    "*.yml",
    "*.yaml",
    "*.txt",
    ".env.example",
)

REQUIRED_CRLF_ATTRIBUTES = ("*.ps1", "*.bat", "*.cmd")

REQUIRED_BINARY_ATTRIBUTES = (
    "*.zip",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.wav",
    "*.mp3",
    "*.mp4",
    "*.mov",
)


def _copy_pcq_contract_fixture(project_root: Path, destination_root: Path) -> None:
    """Copy only the immutable PCQ contract, never generated benchmark runs."""

    source_root = project_root / "benchmarks"
    destination_benchmarks = destination_root / "benchmarks"
    for relative in PCQ_CONTRACT_FILES:
        destination = destination_benchmarks / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_root / relative, destination)


def _policy_payload() -> dict[str, object]:
    return {
        "schema_version": 1,
        "policy_id": "test-policy",
        "policy_version": "1.0.0",
        "profile": "test",
        "release": False,
        "normalization_policy_version": "numen-text-v1",
        "required_metrics": {
            "wer": {
                "required": True,
                "minimum_denominator": 1,
                "minimum_sample_count": 1,
                "minimum_coverage_seconds": 0,
            }
        },
        "corpus_requirements": {},
    }


def _write_corpus_fixture(path: Path, *, missing_media: bool = False) -> Path:
    samples: list[dict[str, object]] = []
    if missing_media:
        samples.append(
            {
                "sample_id": "missing-media",
                "audio_path": "samples/missing.wav",
                "reference_path": "references/missing.json",
                "audio_sha256": "0" * 64,
                "language": "en",
                "duration_seconds": 1.0,
                "split": "test",
            }
        )
    payload = {
        "schema_version": 1,
        "corpus_id": "isolated-test-corpus",
        "corpus_version": "1.0.0",
        "samples": samples,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


def _read_gitattributes(project_root: Path) -> dict[str, frozenset[str]]:
    attributes: dict[str, frozenset[str]] = {}
    for raw_line in (project_root / ".gitattributes").read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        pattern, *values = line.split()
        attributes[pattern] = frozenset(values)
    return attributes


def test_all_bundled_qualification_policies_are_present_and_valid() -> None:
    policies = load_builtin_qualification_policies()

    assert set(policies) == EXPECTED_POLICY_NAMES
    assert all(path.is_file() for path in BUILTIN_POLICY_DIRECTORY.glob("*.json"))
    assert policies["core_text"].release is False
    assert {
        name for name, requirement in policies["core_text"].required_metrics.items() if requirement.required
    } == {"wer", "cer", "rtf"}
    assert policies["full_release"].release is True
    assert policies["full_release"].corpus_requirements["minimum_recordings"] == 30
    assert policies["full_release"].corpus_requirements["minimum_audio_seconds"] == 5400.0


def test_builtin_policy_name_resolves_outside_project_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    resolved = resolve_qualification_policy_path("core_text")
    policy = load_qualification_policy("core_text.json")

    assert resolved == (BUILTIN_POLICY_DIRECTORY / "core_text.json").resolve()
    assert policy.policy_id == "numen-core-text"


def test_policy_loader_accepts_utf8_bom(tmp_path: Path) -> None:
    policy_path = tmp_path / "policy.json"
    serialized = json.dumps(_policy_payload(), ensure_ascii=False).encode("utf-8")
    policy_path.write_bytes(b"\xef\xbb\xbf" + serialized)

    policy = load_qualification_policy(policy_path)

    assert policy.policy_id == "test-policy"


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"release": "false"}, "must be true or false"),
        ({"corpus_requirements": {"minimum_recording": 1}}, "Unknown corpus requirement"),
        (
            {"required_metrics": {"word_error_rate": {"required": True}}},
            "Unsupported metric",
        ),
    ],
)
def test_policy_contract_rejects_ambiguous_or_unknown_fields(
    mutation: dict[str, object],
    message: str,
) -> None:
    payload = _policy_payload()
    payload.update(mutation)

    with pytest.raises(QualificationPolicyError, match=message):
        QualificationPolicy.from_dict(payload)


def test_missing_policy_is_reported_without_python_traceback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest = _write_corpus_fixture(tmp_path / "corpus.json")

    exit_code = main(
        [
            "evaluate",
            "qualify",
            str(manifest),
            "--policy",
            str(tmp_path / "missing-policy.json"),
            "--output",
            str(tmp_path / "qualification.json"),
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 2
    assert "Evaluation policy error:" in captured.err
    assert "was not found" in captured.err
    assert "Traceback" not in captured.err


def test_policy_listing_command_reports_bundled_profiles(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(["evaluate", "policies"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "core_text: non-release" in captured.out
    assert "full_release: release" in captured.out


def test_invalid_run_corpus_is_reported_without_python_traceback(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    detached_manifest = _write_corpus_fixture(
        tmp_path / "invalid-corpus.json",
        missing_media=True,
    )

    exit_code = main(
        [
            "evaluate",
            "run",
            str(detached_manifest),
            "--run-id",
            "invalid-corpus-check",
            "--output-root",
            str(tmp_path / "runs"),
            "--profile",
            "draft",
            "--device",
            "cpu",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 2
    assert "Evaluation input error: Invalid benchmark corpus:" in captured.err
    assert "Traceback" not in captured.err
    assert not (tmp_path / "runs" / "invalid-corpus-check").exists()


def test_pcq_policy_and_governance_lock_reject_tampering(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    _copy_pcq_contract_fixture(project_root, tmp_path)

    assert verify_pcq_contract(tmp_path)["valid"]
    policy_path = tmp_path / "benchmarks" / "policies" / "product_challenge_v1.json"
    payload = json.loads(policy_path.read_text(encoding="utf-8"))
    payload["description"] = "tampered"
    policy_path.write_text(json.dumps(payload), encoding="utf-8")

    assert not verify_pcq_contract(tmp_path)["valid"]
    with pytest.raises(QualificationPolicyError, match="not the trusted"):
        load_qualification_policy(policy_path)


@pytest.mark.parametrize(
    "artifact_name",
    ("ANNOTATION_GUIDE.md", "NORMALIZATION_V1.json", "DATA_GOVERNANCE_TEMPLATE.json"),
)
def test_pcq_lock_rejects_each_governance_artifact_tamper(
    tmp_path: Path,
    artifact_name: str,
) -> None:
    project_root = Path(__file__).resolve().parents[1]
    _copy_pcq_contract_fixture(project_root, tmp_path)
    artifact = tmp_path / "benchmarks" / artifact_name
    artifact.write_bytes(artifact.read_bytes() + b"\n")

    report = verify_pcq_contract(tmp_path)

    assert not report["valid"]
    assert any(artifact_name in failure for failure in report["failures"])


def test_pcq_lock_rejects_intermediate_symlink_directory(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    _copy_pcq_contract_fixture(project_root, tmp_path)
    policies = tmp_path / "benchmarks" / "policies"
    physical_policies = tmp_path / "benchmarks" / "physical-policies"
    policies.rename(physical_policies)
    try:
        policies.symlink_to(physical_policies, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Directory symlinks are unavailable on this platform: {exc}")

    report = verify_pcq_contract(tmp_path)

    assert not report["valid"]
    assert any("symbolic link" in failure for failure in report["failures"])


def test_pcq_contract_matches_trusted_lock_in_source_tree() -> None:
    project_root = Path(__file__).resolve().parents[1]

    report = verify_pcq_contract(project_root)

    assert report["valid"], report["failures"]
    assert report["lock_sha256"] == PCQ_LOCK_SHA256
    assert {record["path"] for record in report["files"]} == {
        relative.as_posix()
        for relative in PCQ_CONTRACT_FILES
        if relative != Path("PCQ_V1_LOCK.json")
    }
    assert all(record["valid"] for record in report["files"])


@pytest.mark.parametrize("relative", PCQ_CONTRACT_FILES)
def test_pcq_contract_files_have_platform_stable_line_endings(relative: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    payload = (project_root / "benchmarks" / relative).read_bytes()

    assert b"\r\n" not in payload


def test_gitattributes_enforces_cross_platform_source_bytes() -> None:
    project_root = Path(__file__).resolve().parents[1]
    attributes = _read_gitattributes(project_root)

    assert attributes["*"] == frozenset({"text=auto"})
    for pattern in REQUIRED_LF_ATTRIBUTES:
        assert {"text", "eol=lf"} <= attributes[pattern]
    for pattern in REQUIRED_CRLF_ATTRIBUTES:
        assert {"text", "eol=crlf"} <= attributes[pattern]
    for pattern in REQUIRED_BINARY_ATTRIBUTES:
        assert "binary" in attributes[pattern]
