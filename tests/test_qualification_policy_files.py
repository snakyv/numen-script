from __future__ import annotations

import json
from pathlib import Path

import pytest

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
    "product_challenge_v1",
    "repair_safety",
    "silence_safety",
}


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
    project_root = Path(__file__).resolve().parents[1]
    manifest = project_root / "benchmarks" / "corpus.public-smoke.local.json"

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
    project_root = Path(__file__).resolve().parents[1]
    source_manifest = project_root / "benchmarks" / "corpus.public-smoke.local.json"
    detached_manifest = tmp_path / "detached-corpus.local.json"
    detached_manifest.write_text(source_manifest.read_text(encoding="utf-8"), encoding="utf-8")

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
