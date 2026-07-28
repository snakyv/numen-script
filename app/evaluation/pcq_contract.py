from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.evaluation.identity import normalize_relative_path, sha256_file

PCQ_POLICY_ID = "numen-product-challenge-v1"
PCQ_POLICY_PROFILE = "product_challenge_v1"
PCQ_LOCK_RELATIVE_PATH = Path("benchmarks/PCQ_V1_LOCK.json")
PCQ_LOCK_SHA256 = "3ef02c49b139fadba25606ef3f54cf6559eec50ae7ebf5177c42682076c802bb"


def _inside(root: Path, candidate: Path) -> bool:
    try:
        candidate.relative_to(root)
    except ValueError:
        return False
    return True


def _locked_file(root: Path, relative_value: Any) -> Path:
    relative = normalize_relative_path(str(relative_value))
    unresolved = root
    for component in Path(relative).parts:
        unresolved /= component
        if unresolved.is_symlink():
            raise ValueError(f"Locked PCQ artifact must not use a symbolic link: {relative!r}.")
    candidate = unresolved.resolve()
    if not _inside(root, candidate):
        raise ValueError(f"PCQ lock path escapes benchmarks root: {relative!r}.")
    return candidate


def load_pcq_lock(project_root: Path | str | None = None) -> dict[str, Any]:
    root = (
        Path(project_root).expanduser().resolve()
        if project_root is not None
        else Path(__file__).resolve().parents[2]
    )
    lock_path = root / PCQ_LOCK_RELATIVE_PATH
    if not lock_path.is_file() or lock_path.is_symlink():
        raise ValueError(f"Trusted PCQ lock is missing or unsafe: {lock_path}.")
    actual_lock_digest = sha256_file(lock_path)
    if actual_lock_digest != PCQ_LOCK_SHA256:
        raise ValueError(
            "Trusted PCQ lock SHA-256 mismatch: "
            f"expected {PCQ_LOCK_SHA256}, got {actual_lock_digest}."
        )
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Trusted PCQ lock root must be a JSON object.")
    if payload.get("schema_version") != 1 or payload.get("contract_id") != "numen-pcq-v1":
        raise ValueError("Trusted PCQ lock schema/contract identifier is invalid.")
    return payload


def verify_pcq_contract(project_root: Path | str | None = None) -> dict[str, Any]:
    root = (
        Path(project_root).expanduser().resolve()
        if project_root is not None
        else Path(__file__).resolve().parents[2]
    )
    failures: list[str] = []
    try:
        lock = load_pcq_lock(root)
    except Exception as exc:
        return {
            "valid": False,
            "contract_id": "numen-pcq-v1",
            "lock_sha256": None,
            "files": [],
            "failures": [f"{type(exc).__name__}: {exc}"],
        }

    benchmarks_root = (root / "benchmarks").resolve()
    records: list[dict[str, Any]] = []
    raw_records: list[tuple[str, Any]] = []
    policy = lock.get("qualification_policy")
    if isinstance(policy, dict):
        raw_records.append(("qualification_policy", policy))
    else:
        failures.append("PCQ lock qualification_policy must be an object.")
    governance = lock.get("governance_artifacts")
    if isinstance(governance, list):
        raw_records.extend(("governance", item) for item in governance)
    else:
        failures.append("PCQ lock governance_artifacts must be an array.")

    for kind, record in raw_records:
        if not isinstance(record, dict):
            failures.append(f"PCQ lock {kind} record must be an object.")
            continue
        path_value = record.get("path")
        expected_digest = record.get("sha256")
        try:
            path = _locked_file(benchmarks_root, path_value)
        except (TypeError, ValueError) as exc:
            failures.append(str(exc))
            continue
        relative = path.relative_to(benchmarks_root).as_posix()
        if not path.is_file() or path.is_symlink():
            failures.append(f"Locked PCQ artifact is missing or unsafe: {relative}.")
            continue
        actual_digest = sha256_file(path)
        records.append(
            {
                "kind": kind,
                "path": relative,
                "expected_sha256": expected_digest,
                "actual_sha256": actual_digest,
                "valid": actual_digest == expected_digest,
            }
        )
        if actual_digest != expected_digest:
            failures.append(
                f"Locked PCQ artifact SHA-256 mismatch for {relative}: "
                f"expected {expected_digest}, got {actual_digest}."
            )
    return {
        "valid": not failures,
        "contract_id": str(lock.get("contract_id")),
        "lock_sha256": PCQ_LOCK_SHA256,
        "files": records,
        "failures": failures,
    }


def assert_trusted_pcq_policy(
    policy_path: Path | str,
    *,
    semantic_identity: str,
    project_root: Path | str | None = None,
) -> None:
    root = (
        Path(project_root).expanduser().resolve()
        if project_root is not None
        else Path(__file__).resolve().parents[2]
    )
    contract = verify_pcq_contract(root)
    if not contract["valid"]:
        raise ValueError(f"PCQ integrity contract failed: {contract['failures']}")
    lock = load_pcq_lock(root)
    record = lock["qualification_policy"]
    expected_bytes = str(record["sha256"])
    expected_semantics = str(record["semantic_identity"])
    candidate = Path(policy_path).expanduser().resolve()
    if not candidate.is_file() or candidate.is_symlink():
        raise ValueError(f"PCQ policy is missing or unsafe: {candidate}.")
    actual_bytes = sha256_file(candidate)
    if actual_bytes != expected_bytes:
        raise ValueError(
            "PCQ policy bytes are not the trusted product_challenge_v1 policy: "
            f"expected {expected_bytes}, got {actual_bytes}."
        )
    if semantic_identity != expected_semantics:
        raise ValueError(
            "PCQ policy semantic identity mismatch: "
            f"expected {expected_semantics}, got {semantic_identity}."
        )


__all__ = [
    "PCQ_LOCK_RELATIVE_PATH",
    "PCQ_LOCK_SHA256",
    "PCQ_POLICY_ID",
    "PCQ_POLICY_PROFILE",
    "assert_trusted_pcq_policy",
    "load_pcq_lock",
    "verify_pcq_contract",
]
