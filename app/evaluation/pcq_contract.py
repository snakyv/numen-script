from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.evaluation.identity import normalize_relative_path, sha256_file

PCQ_POLICY_ID = "numen-product-challenge-v1"
PCQ_POLICY_PROFILE = "product_challenge_v1"
PCQ_LOCK_RELATIVE_PATH = Path("benchmarks/PCQ_V1_LOCK.json")
PCQ_LOCK_SHA256 = "3ef02c49b139fadba25606ef3f54cf6559eec50ae7ebf5177c42682076c802bb"

PCQ_V2_POLICY_ID = "numen-product-challenge-v2"
PCQ_V2_POLICY_PROFILE = "product_challenge_v2"
PCQ_V2_LOCK_RELATIVE_PATH = Path("benchmarks/PCQ_V2_LOCK.json")
# Updated only when the reviewed lock bytes intentionally change.
PCQ_V2_LOCK_SHA256 = "fefa8e2a248bd32fded6cfb46edb8dfc6d4e3ed489682e55e6ddce733be68c9b"


def _contract(version: str) -> dict[str, Any]:
    if version == "v1":
        return {
            "contract_id": "numen-pcq-v1",
            "policy_id": PCQ_POLICY_ID,
            "policy_profile": PCQ_POLICY_PROFILE,
            "lock_path": PCQ_LOCK_RELATIVE_PATH,
            "lock_sha256": PCQ_LOCK_SHA256,
        }
    if version == "v2":
        return {
            "contract_id": "numen-pcq-v2",
            "policy_id": PCQ_V2_POLICY_ID,
            "policy_profile": PCQ_V2_POLICY_PROFILE,
            "lock_path": PCQ_V2_LOCK_RELATIVE_PATH,
            "lock_sha256": PCQ_V2_LOCK_SHA256,
        }
    raise ValueError(f"Unsupported PCQ contract version: {version!r}.")


def pcq_contract_version(*, policy_id: str = "", profile: str = "") -> str:
    if policy_id == PCQ_V2_POLICY_ID or profile == PCQ_V2_POLICY_PROFILE:
        return "v2"
    if policy_id == PCQ_POLICY_ID or profile == PCQ_POLICY_PROFILE:
        return "v1"
    raise ValueError("Policy is not a trusted Product Challenge policy.")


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


def load_pcq_lock(
    project_root: Path | str | None = None,
    *,
    version: str = "v1",
) -> dict[str, Any]:
    root = (
        Path(project_root).expanduser().resolve()
        if project_root is not None
        else Path(__file__).resolve().parents[2]
    )
    descriptor = _contract(version)
    lock_path = root / descriptor["lock_path"]
    if not lock_path.is_file() or lock_path.is_symlink():
        raise ValueError(f"Trusted PCQ lock is missing or unsafe: {lock_path}.")
    actual_lock_digest = sha256_file(lock_path)
    if actual_lock_digest != descriptor["lock_sha256"]:
        raise ValueError(
            "Trusted PCQ lock SHA-256 mismatch: "
            f"expected {descriptor['lock_sha256']}, got {actual_lock_digest}."
        )
    payload = json.loads(lock_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Trusted PCQ lock root must be a JSON object.")
    if payload.get("schema_version") != 1 or payload.get("contract_id") != descriptor["contract_id"]:
        raise ValueError("Trusted PCQ lock schema/contract identifier is invalid.")
    return payload


def verify_pcq_contract(
    project_root: Path | str | None = None,
    *,
    version: str = "v1",
) -> dict[str, Any]:
    root = (
        Path(project_root).expanduser().resolve()
        if project_root is not None
        else Path(__file__).resolve().parents[2]
    )
    descriptor = _contract(version)
    failures: list[str] = []
    try:
        lock = load_pcq_lock(root, version=version)
    except Exception as exc:
        return {
            "valid": False,
            "contract_id": descriptor["contract_id"],
            "lock_sha256": None,
            "files": [],
            "failures": [f"{type(exc).__name__}: {exc}"],
        }

    benchmarks_root = (root / "benchmarks").resolve()
    records: list[dict[str, Any]] = []
    raw_records: list[tuple[str, Any]] = []
    for field_name, kind in (
        ("qualification_policy", "qualification_policy"),
        ("regression_rules", "regression_rules"),
    ):
        record = lock.get(field_name)
        if record is not None:
            if isinstance(record, dict):
                raw_records.append((kind, record))
            else:
                failures.append(f"PCQ lock {field_name} must be an object.")
    if not any(kind == "qualification_policy" for kind, _ in raw_records):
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
        try:
            path = _locked_file(benchmarks_root, record.get("path"))
        except (TypeError, ValueError) as exc:
            failures.append(str(exc))
            continue
        relative = path.relative_to(benchmarks_root).as_posix()
        if not path.is_file() or path.is_symlink():
            failures.append(f"Locked PCQ artifact is missing or unsafe: {relative}.")
            continue
        actual_digest = sha256_file(path)
        expected_digest = record.get("sha256")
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
        "lock_sha256": descriptor["lock_sha256"],
        "files": records,
        "failures": failures,
    }


def assert_trusted_pcq_policy(
    policy_path: Path | str,
    *,
    semantic_identity: str,
    project_root: Path | str | None = None,
    version: str = "v1",
) -> None:
    root = (
        Path(project_root).expanduser().resolve()
        if project_root is not None
        else Path(__file__).resolve().parents[2]
    )
    contract = verify_pcq_contract(root, version=version)
    if not contract["valid"]:
        raise ValueError(f"PCQ integrity contract failed: {contract['failures']}")
    lock = load_pcq_lock(root, version=version)
    record = lock["qualification_policy"]
    expected_bytes = str(record["sha256"])
    expected_semantics = str(record["semantic_identity"])
    candidate = Path(policy_path).expanduser().resolve()
    if not candidate.is_file() or candidate.is_symlink():
        raise ValueError(f"PCQ policy is missing or unsafe: {candidate}.")
    actual_bytes = sha256_file(candidate)
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"PCQ policy bytes are not the trusted product_challenge_{version} policy: "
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
    "PCQ_V2_LOCK_RELATIVE_PATH",
    "PCQ_V2_LOCK_SHA256",
    "PCQ_V2_POLICY_ID",
    "PCQ_V2_POLICY_PROFILE",
    "assert_trusted_pcq_policy",
    "load_pcq_lock",
    "pcq_contract_version",
    "verify_pcq_contract",
]
