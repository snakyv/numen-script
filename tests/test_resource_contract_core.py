from __future__ import annotations

import json
import unittest
from dataclasses import FrozenInstanceError

from app.core.resource_contract import (
    RESOURCE_CONTRACT_VERSION,
    AdmissionStatus,
    ExecutionResourceContract,
    ResourceSnapshot,
    ResourceUnavailableError,
    StageRequirements,
)


class ResourceContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = ExecutionResourceContract(100, 50, 16_000, 60.0)
        self.requirements = StageRequirements("asr", 200, 150)

    def test_exact_capacity_is_admitted(self) -> None:
        decision = self.contract.assess(self.requirements, ResourceSnapshot(300, 200))
        self.assertEqual(decision.status, AdmissionStatus.ADMITTED)
        decision.require_admitted()

    def test_insufficient_ram_is_denied(self) -> None:
        decision = self.contract.assess(self.requirements, ResourceSnapshot(299, 200))
        self.assertEqual(decision.status, AdmissionStatus.DENIED)
        with self.assertRaises(ResourceUnavailableError):
            decision.require_admitted()

    def test_insufficient_disk_is_denied(self) -> None:
        self.assertEqual(
            self.contract.assess(self.requirements, ResourceSnapshot(300, 199)).status,
            AdmissionStatus.DENIED,
        )

    def test_unknown_ram_is_not_permission(self) -> None:
        decision = self.contract.assess(self.requirements, ResourceSnapshot(None, 200))
        self.assertEqual(decision.status, AdmissionStatus.UNKNOWN)
        with self.assertRaises(ResourceUnavailableError):
            decision.require_admitted()

    def test_unknown_disk_is_not_permission(self) -> None:
        self.assertEqual(
            self.contract.assess(self.requirements, ResourceSnapshot(300, None)).status,
            AdmissionStatus.UNKNOWN,
        )

    def test_known_shortage_takes_precedence_over_unknown(self) -> None:
        decision = self.contract.assess(self.requirements, ResourceSnapshot(299, None))
        self.assertEqual(decision.status, AdmissionStatus.DENIED)
        self.assertEqual(len(decision.reasons), 2)

    def test_resident_memory_is_not_added_implicitly(self) -> None:
        requirements = StageRequirements("warm-asr", 0, 0)
        self.contract.assess(requirements, ResourceSnapshot(100, 50)).require_admitted()

    def test_contract_and_decision_are_json_serializable(self) -> None:
        encoded = json.loads(json.dumps(self.contract.to_dict(), allow_nan=False))
        self.assertEqual(encoded["version"], RESOURCE_CONTRACT_VERSION)
        decision = self.contract.assess(self.requirements, ResourceSnapshot(300, 200))
        self.assertEqual(json.loads(json.dumps(decision.to_dict()))["status"], "admitted")

    def test_snapshot_rejects_negative_and_boolean_values(self) -> None:
        for value in (-1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                ResourceSnapshot(value, 10)

    def test_requirements_reject_invalid_values(self) -> None:
        for arguments in (
            ("", 0, 0),
            (" ", 0, 0),
            (1, 0, 0),
            ("asr", -1, 0),
            ("asr", 0, True),
        ):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                StageRequirements(*arguments)

    def test_deadline_rejects_nonfinite_and_nonpositive_values(self) -> None:
        for deadline in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(deadline=deadline), self.assertRaises(ValueError):
                ExecutionResourceContract(0, 0, 1, deadline)

    def test_audio_cap_must_be_positive_integer(self) -> None:
        for cap in (0, -1, True, 1.5):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                ExecutionResourceContract(0, 0, cap, 1)

    def test_contract_is_immutable(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            self.contract.reserve_ram_bytes = 0


if __name__ == "__main__":
    unittest.main()