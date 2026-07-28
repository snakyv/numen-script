from __future__ import annotations

from pathlib import Path

from app.evaluation.doctor import run_pcq_doctor


def test_pcq_doctor_fails_closed_without_release_prerequisites() -> None:
    project_root = Path(__file__).resolve().parents[1]

    report = run_pcq_doctor(
        project_root / "benchmarks" / "corpus_v2.json",
        policy_path="product_challenge_v1",
        hardware_label="test-hardware",
        release_mode=True,
        project_root=project_root,
        environ={},
    )
    checks = {check.name: check for check in report.checks}

    assert not report.passed
    assert checks["hf_token"].status == "failed"
    assert checks["model_revision"].status == "failed"
    assert checks["corpus_qualification"].status == "failed"
    assert checks["pcq_integrity_contract"].status == "passed"
