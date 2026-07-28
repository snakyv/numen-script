from __future__ import annotations

from pathlib import Path
from typing import Any

from app.evaluation.artifacts import EvaluationArtifactStore
from app.evaluation.environment import calculate_model_identity
from app.evaluation.identity import semantic_identity, sha256_file
from app.evaluation.qualification import load_qualification_policy
from app.storage.manifest import write_json

_CORPUS_ROOT = "c" * 64
_NORMALIZATION_DIGEST = "1" * 64
_ANNOTATION_GUIDE_DIGEST = "2" * 64
_GOVERNANCE_DIGEST = "3" * 64


def measured_envelope(value: float = 0.0) -> dict[str, Any]:
    return {
        "status": "measured",
        "value": value,
        "numerator": value,
        "denominator": 10_000,
        "sample_count": 100,
        "coverage_seconds": 10_000.0,
        "reason": None,
        "policy_decision": "required",
    }


def write_qualified_run(root: Path) -> None:
    """Create self-consistent schema-v3 release evidence without neural inference."""

    policy = load_qualification_policy("full_release")
    availability = {
        name: measured_envelope(
            1.0
            if name in {"short_utterance_recall", "alignment_word_coverage", "repair_acceptance_precision"}
            else 0.0
        )
        for name, requirement in policy.required_metrics.items()
        if requirement.required
    }
    packages = {
        "faster-whisper": "1.2.1",
        "ctranslate2": "4.8.0",
        "torch": "2.8.0",
        "whisperx": "3.8.6",
        "pyannote.audio": "4.0.5",
    }
    model_revision = "0123456789abcdef0123456789abcdef01234567"
    model_identity = calculate_model_identity(
        packages,
        model_identifier="large-v3",
        model_revision=model_revision,
        model_files_sha256=None,
    )
    environment = {
        "source_clean": True,
        "git_dirty": False,
        "model_identity_complete": True,
        "model_revision": model_revision,
        "model_files_sha256": None,
        "packages": packages,
        "source_identity": "b" * 64,
        "dependency_identity": "d" * 64,
        "model_identity": model_identity,
        "model_identifier": "large-v3",
    }
    aggregate = {
        "sample_count": 1,
        "requested_sample_count": 1,
        "failed_sample_count": 0,
        "wer": 0.0,
        "cer": 0.0,
        "rtf": 0.5,
        "processing_seconds_p95": 0.5,
        "metric_availability": availability,
    }
    qualification = {
        "qualified": True,
        "release_eligible": True,
        "profile": "full_release",
        "issues": [],
    }
    configuration = {
        "configuration_identity": "f" * 64,
        "profile": "balanced",
        "evaluation_run": {"performance_mode": "warm", "random_seed": 20_260_720},
    }
    corpus_manifest = {
        "schema_version": 2,
        "corpus_id": "pcq-fixture",
        "corpus_version": "1.0.0",
        "created_at_utc": "2026-07-20T00:00:00+00:00",
        "description": "Synthetic contract fixture; never product quality evidence.",
        "metadata": {"fixture": True},
        "annotation_policy_version": "numen-annotation-v1",
        "normalization_policy_version": "numen-text-v1",
        "state": "frozen",
        "tier1_languages": ["en"],
        "corpus_revision": "pcq-fixture-r1",
        "frozen_at_utc": "2026-07-20T00:00:00+00:00",
        "annotation_guide_path": "ANNOTATION_GUIDE.md",
        "annotation_guide_digest": _ANNOTATION_GUIDE_DIGEST,
        "normalization_policy_path": "NORMALIZATION_V1.json",
        "normalization_policy_digest": _NORMALIZATION_DIGEST,
        "data_governance_path": "DATA_GOVERNANCE.json",
        "data_governance_digest": _GOVERNANCE_DIGEST,
        "samples": [
            {
                "sample_id": "sample-1",
                "audio_path": "samples/sample-1.wav",
                "reference_path": "references/sample-1.json",
                "audio_sha256": "4" * 64,
                "reference_sha256": "5" * 64,
                "reference_schema_version": 2,
                "language": "en",
                "duration_seconds": 1.0,
                "split": "test",
                "source_group_id": "source-1",
                "speaker_group_ids": ["speaker-1"],
                "tags": [],
                "expected_speakers": 1,
                "contains_music": False,
                "contains_code_switching": False,
                "difficulty": "hard",
                "annotation": {
                    "state": "frozen",
                    "annotator_id": "annotator-1",
                    "reviewer_id": "reviewer-1",
                    "adjudicator_id": "adjudicator-1",
                    "secondary_annotator_id": "annotator-2",
                    "annotated_at_utc": "2026-07-19T00:00:00+00:00",
                    "reviewed_at_utc": "2026-07-19T01:00:00+00:00",
                    "frozen_at_utc": "2026-07-20T00:00:00+00:00",
                    "tool_name": "fixture",
                    "tool_version": "1",
                    "policy_version": "numen-annotation-v1",
                    "agreement_score": 1.0,
                    "adjudication_required": True,
                    "adjudication_complete": True,
                    "notes": "Synthetic fixture only.",
                },
                "audio_size_bytes": 32_044,
                "reference_size_bytes": 1_024,
                "license_record_id": "license-1",
                "consent_record_id": "consent-1",
                "metadata": {"fixture": True},
            }
        ],
    }
    revision = {
        "corpus_id": "pcq-fixture",
        "revision": "pcq-fixture-r1",
        "manifest_sha256": semantic_identity(corpus_manifest),
        "root_sha256": _CORPUS_ROOT,
        "normalization_digest": _NORMALIZATION_DIGEST,
        "annotation_guide_digest": _ANNOTATION_GUIDE_DIGEST,
        "data_governance_digest": _GOVERNANCE_DIGEST,
        "frozen_at_utc": "2026-07-20T00:00:00+00:00",
    }
    samples = [
        {
            "sample_id": "sample-1",
            "status": "completed",
            "split": "test",
            "language": "en",
            "difficulty": "hard",
            "tags": [],
            "duration_seconds": 1.0,
            "source_group_id": "source-1",
            "reference_sha256": "5" * 64,
            "plan_hash": "6" * 64,
            "metrics": {"text": {"wer": 0.0, "cer": 0.0}},
            "runtime": {"rtf": 0.5, "processing_seconds": 0.5},
        }
    ]
    state = {
        "run_id": "qualified",
        "corpus_identity": _CORPUS_ROOT,
        "evaluation_policy_identity": policy.identity,
        "source_identity": environment["source_identity"],
        "configuration_identity": configuration["configuration_identity"],
    }

    store = EvaluationArtifactStore(root)
    artifacts = {
        "environment.json": environment,
        "aggregate.json": aggregate,
        "buckets.json": {},
        "qualification.json": qualification,
        "corpus_qualification.json": qualification,
        "per_sample.json": {"samples": samples},
        "run_state.json": state,
        "corpus_manifest.json": corpus_manifest,
        "corpus_revision.json": revision,
        "evaluation_policy.json": policy.to_dict(),
    }
    for name, payload in artifacts.items():
        store.write_json(name, payload)
    store.write_integrity_manifest([store.record(name, kind="run") for name in sorted(artifacts)])
    write_json(
        root / "run.json",
        {
            "schema_version": 3,
            "run_id": "qualified",
            "created_at_utc": "2026-07-20T00:00:00+00:00",
            "corpus_identity": _CORPUS_ROOT,
            "corpus_revision": "pcq-fixture-r1",
            "evaluation_policy_identity": policy.identity,
            "source_identity": environment["source_identity"],
            "dependency_identity": environment["dependency_identity"],
            "model_identity": environment["model_identity"],
            "normalization_policy_digest": _NORMALIZATION_DIGEST,
            "annotation_guide_digest": _ANNOTATION_GUIDE_DIGEST,
            "data_governance_digest": _GOVERNANCE_DIGEST,
            "artifact_manifest_sha256": sha256_file(root / "artifact_manifest.json"),
            "aggregate": aggregate,
            "environment": environment,
            "configuration": configuration,
            "qualification": qualification,
            "metric_availability": availability,
            "buckets": {},
            "samples": samples,
            "metadata": {"fixture": True},
        },
    )


__all__ = ["measured_envelope", "write_qualified_run"]
