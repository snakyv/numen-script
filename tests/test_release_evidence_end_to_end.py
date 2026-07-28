from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from app.evaluation.artifacts import verify_quality_run_integrity
from app.evaluation.baseline import create_baseline, verify_baseline
from app.evaluation.evidence import build_evidence_bundle, verify_evidence_bundle
from scripts.verify_release_evidence import verify_baseline as verify_baseline_independently
from scripts.verify_release_evidence import verify_bundle
from tests.pcq_fixtures import write_qualified_run


def _tamper_zip(source: Path, destination: Path) -> None:
    with zipfile.ZipFile(source) as archive:
        members = [(item, archive.read(item.filename)) for item in archive.infolist()]
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for info, data in members:
            if info.filename == "release_summary.json":
                payload = json.loads(data)
                payload["run_id"] = "tampered"
                data = json.dumps(payload, sort_keys=True).encode()
            archive.writestr(info, data)


def test_qualify_promote_bundle_and_independent_verify(tmp_path: Path) -> None:
    run = tmp_path / "run"
    write_qualified_run(run)

    run_valid, failures = verify_quality_run_integrity(run)
    baseline = create_baseline(run, tmp_path / "baseline")
    evidence = build_evidence_bundle(run, tmp_path / "evidence.zip")

    assert run_valid, failures
    assert verify_baseline(baseline)
    assert verify_baseline_independently(baseline)["valid"]
    assert verify_evidence_bundle(evidence.path)["valid"]
    assert verify_bundle(Path(evidence.path))["valid"]

    with zipfile.ZipFile(evidence.path) as archive:
        names = set(archive.namelist())
        summary = json.loads(archive.read("release_summary.json"))
    assert "release_summary.json" in names
    assert all(item.get("sample_key") != "sample-1" for item in summary["samples"])
    assert all("sample_id" not in item for item in summary["samples"])
    assert all("hypothesis_text" not in item for item in summary["samples"])


def test_tampered_or_interrupted_evidence_fails_closed(tmp_path: Path) -> None:
    run = tmp_path / "run"
    write_qualified_run(run)
    evidence = build_evidence_bundle(run, tmp_path / "evidence.zip")
    tampered = tmp_path / "evidence-tampered.zip"
    _tamper_zip(Path(evidence.path), tampered)

    assert not verify_evidence_bundle(tampered)["valid"]
    assert not verify_bundle(tampered)["valid"]

    (run / "aggregate.json").write_text("{}\n", encoding="utf-8")
    valid, failures = verify_quality_run_integrity(run)
    assert not valid
    assert failures
    with pytest.raises(ValueError, match="corrupt evidence"):
        build_evidence_bundle(run, tmp_path / "interrupted.zip")


def test_legacy_release_baseline_is_rejected_even_if_marked_qualified(tmp_path: Path) -> None:
    run = tmp_path / "legacy"
    run.mkdir()
    (run / "run.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "run_id": "legacy",
                "aggregate": {"sample_count": 1, "failed_sample_count": 0},
                "environment": {
                    "source_clean": True,
                        "git_dirty": False,
                        "model_identity_complete": True,
                        "model_identifier": "large-v3",
                        "model_revision": "0123456789abcdef0123456789abcdef01234567",
                },
                "qualification": {"release_eligible": True},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="schema v3"):
        create_baseline(run, tmp_path / "baseline")
