from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from app.core.models import TranscriptSegment
from app.pipeline import PipelineContext, PipelineExecutor
from app.pipeline.errors import (
    PipelineCancelledError,
    PipelineOwnershipLostError,
    StageDependencyError,
)
from app.pipeline.graph import PipelineGraph
from app.pipeline.runner import _source_path
from app.pipeline.stage import JsonPipelineStage
from app.pipeline.stages import AssemblyInput, TranscriptAssemblyStage


class _CountingStage(JsonPipelineStage[int, int]):
    stage_id = "counting"
    stage_version = "1"
    stage_label = "Counting"

    def __init__(self, calls: list[int], *, dependency: tuple[str, ...] = ()) -> None:
        self.calls = calls
        self.dependencies = dependency

    def fingerprint_payload(self, context: PipelineContext, stage_input: int) -> Any:
        return {"value": stage_input}

    def execute(self, context: PipelineContext, stage_input: int) -> int:
        self.calls.append(stage_input)
        return stage_input * 2

    def encode(self, value: int) -> dict[str, Any]:
        return {"value": value}

    def decode(self, payload: dict[str, Any]) -> int:
        return int(payload["value"])

    def validate(self, value: int) -> None:
        if value < 0:
            raise ValueError("negative output")


def _context(tmp_path: Path, *, execution_id: str, cancelled: bool = False) -> PipelineContext:
    return PipelineContext(
        execution_id=execution_id,
        job_id=None,
        run_id=None,
        input_path=tmp_path / "audio.wav",
        output_directory=tmp_path,
        logger=logging.getLogger("typed-pipeline-test"),
        cancellation_check=(lambda: cancelled),
    )


def _executor(tmp_path: Path, *, execution_id: str, cancelled: bool = False) -> PipelineExecutor:
    return PipelineExecutor(
        context=_context(tmp_path, execution_id=execution_id, cancelled=cancelled),
        manifest_path=tmp_path / "pipeline_manifest.json",
        artifacts_directory=tmp_path / "pipeline_artifacts",
        input_fingerprint="input-v1",
    )


def test_stage_executor_reuses_verified_artifact_and_recomputes_corruption(tmp_path: Path) -> None:
    calls: list[int] = []
    first = _executor(tmp_path, execution_id="run-1").run(_CountingStage(calls), 21)
    assert first.value == 42
    assert first.reused is False
    assert calls == [21]

    second = _executor(tmp_path, execution_id="run-2").run(_CountingStage(calls), 21)
    assert second.value == 42
    assert second.reused is True
    assert calls == [21]

    artifact_path = tmp_path / second.artifacts[0].path
    artifact_path.write_text('{"corrupted": true}', encoding="utf-8")

    third = _executor(tmp_path, execution_id="run-3").run(_CountingStage(calls), 21)
    assert third.value == 42
    assert third.reused is False
    assert calls == [21, 21]


def test_stage_fingerprint_change_forces_recompute(tmp_path: Path) -> None:
    calls: list[int] = []
    _executor(tmp_path, execution_id="run-1").run(_CountingStage(calls), 2)
    changed = _executor(tmp_path, execution_id="run-2").run(_CountingStage(calls), 3)
    assert changed.reused is False
    assert changed.value == 6
    assert calls == [2, 3]


def test_stage_executor_checks_cancellation_before_execution(tmp_path: Path) -> None:
    calls: list[int] = []
    executor = _executor(tmp_path, execution_id="run-cancelled", cancelled=True)
    with pytest.raises(PipelineCancelledError):
        executor.run(_CountingStage(calls), 1)
    assert calls == []


def test_typed_boundaries_include_verified_cache_reuse(tmp_path: Path) -> None:
    calls: list[int] = []
    boundaries: list[tuple[str, str]] = []
    context = replace(
        _context(tmp_path, execution_id="boundaries"),
        stage_callback=lambda stage, state: boundaries.append((stage, state)),
    )
    executor = PipelineExecutor(
        context=context, manifest_path=tmp_path / "pipeline_manifest.json",
        artifacts_directory=tmp_path / "pipeline_artifacts", input_fingerprint="input-v1",
    )
    executor.run(_CountingStage(calls), 2)
    executor.run(_CountingStage(calls), 2)
    assert boundaries == [
        ("counting", "started"), ("counting", "finished"),
        ("counting", "started"), ("counting", "reused"),
    ]
    assert calls == [2]


def test_inline_deadline_rejects_result_before_cache_artifact_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from app.core.resource_contract import ExecutionResourceContract, ResourceUnavailableError

    now = [0.0]
    monkeypatch.setattr("app.pipeline.executor.time.monotonic", lambda: now[0])

    class SlowStage(_CountingStage):
        def execute(self, context: PipelineContext, stage_input: int) -> int:
            now[0] = 11.0
            return super().execute(context, stage_input)

    plan = SimpleNamespace(
        plan_hash="test", plan_version="7",
        resource_contract=ExecutionResourceContract(0, 0, 16000, 10, "enforce"),
    )
    executor = PipelineExecutor(
        context=_context(tmp_path, execution_id="deadline").with_plan(plan),
        manifest_path=tmp_path / "pipeline_manifest.json",
        artifacts_directory=tmp_path / "pipeline_artifacts", input_fingerprint="input-v1",
    )
    with pytest.raises(ResourceUnavailableError, match="deadline"):
        executor.run(SlowStage([]), 2)
    assert list((tmp_path / "pipeline_artifacts").iterdir()) == []
    manifest = json.loads((tmp_path / "pipeline_manifest.json").read_text())
    assert manifest["stages"]["counting"]["status"] == "failed"


def test_pipeline_graph_rejects_cycles() -> None:
    first = _CountingStage([], dependency=("second",))
    first.stage_id = "first"
    second = _CountingStage([], dependency=("first",))
    second.stage_id = "second"
    with pytest.raises(StageDependencyError):
        PipelineGraph((first, second))


def test_assembly_merges_orphan_connector_boundary_without_changing_words(tmp_path: Path) -> None:
    stage = TranscriptAssemblyStage()
    segments = (
        TranscriptSegment(
            id=1,
            start=0.0,
            end=2.0,
            text="Also, I'm a football player and.",
        ),
        TranscriptSegment(
            id=2,
            start=2.15,
            end=4.0,
            text="a member of one volunteer organization.",
        ),
    )
    output = stage.execute(
        _context(tmp_path, execution_id="assembly"),
        AssemblyInput(segments=segments, audio_duration_seconds=5.0),
    )
    stage.validate(output)
    assert output.merge_count == 1
    assert output.removed_boundary_punctuation == 1
    assert len(output.assembled_segments) == 1
    assert output.assembled_segments[0].text == (
        "Also, I'm a football player and a member of one volunteer organization."
    )
    assert segments[0].text.endswith("and.")


def test_assembly_does_not_merge_different_speakers_or_long_pause(tmp_path: Path) -> None:
    stage = TranscriptAssemblyStage()
    different_speakers = (
        TranscriptSegment(id=1, start=0.0, end=1.0, text="And.", speaker="A"),
        TranscriptSegment(id=2, start=1.1, end=2.0, text="then we continue.", speaker="B"),
    )
    output = stage.execute(
        _context(tmp_path, execution_id="speakers"),
        AssemblyInput(segments=different_speakers, audio_duration_seconds=3.0),
    )
    stage.validate(output)
    assert len(output.assembled_segments) == 2
    assert output.warnings
    assert "speaker boundary" in output.warnings[0]

    long_pause = (
        TranscriptSegment(id=1, start=0.0, end=1.0, text="And."),
        TranscriptSegment(id=2, start=4.0, end=5.0, text="then we continue."),
    )
    output = stage.execute(
        _context(tmp_path, execution_id="pause"),
        AssemblyInput(segments=long_pause, audio_duration_seconds=6.0),
    )
    stage.validate(output)
    assert len(output.assembled_segments) == 2
    assert output.warnings
    assert "pause 3.000s exceeds 2.800s" in output.warnings[0]


class _CancelAfterExecuteStage(_CountingStage):
    stage_id = "cancel-after"

    def __init__(self, calls: list[int], cancellation_state: dict[str, bool]) -> None:
        super().__init__(calls)
        self.cancellation_state = cancellation_state

    def execute(self, context: PipelineContext, stage_input: int) -> int:
        result = super().execute(context, stage_input)
        self.cancellation_state["cancelled"] = True
        return result


class _LoseOwnershipAfterExecuteStage(_CountingStage):
    stage_id = "ownership-after"

    def __init__(self, calls: list[int], ownership_state: dict[str, bool]) -> None:
        super().__init__(calls)
        self.ownership_state = ownership_state

    def execute(self, context: PipelineContext, stage_input: int) -> int:
        result = super().execute(context, stage_input)
        self.ownership_state["owned"] = False
        return result


class _PlanIndependentStage(_CountingStage):
    stage_id = "plan-independent"

    def plan_fingerprint_payload(self, context: PipelineContext) -> Any:
        return None


def test_executor_rejects_missing_dependencies(tmp_path: Path) -> None:
    stage = _CountingStage([], dependency=("missing",))
    with pytest.raises(StageDependencyError):
        _executor(tmp_path, execution_id="dependency").run(stage, 1)


def test_cancellation_after_execute_never_commits_completed_stage(tmp_path: Path) -> None:
    cancellation_state = {"cancelled": False}
    context = PipelineContext(
        execution_id="cancel-after",
        job_id=None,
        run_id=None,
        input_path=tmp_path / "audio.wav",
        output_directory=tmp_path,
        logger=logging.getLogger("typed-pipeline-cancel-after"),
        cancellation_check=lambda: cancellation_state["cancelled"],
    )
    executor = PipelineExecutor(
        context=context,
        manifest_path=tmp_path / "pipeline_manifest.json",
        artifacts_directory=tmp_path / "pipeline_artifacts",
        input_fingerprint="input-v1",
    )
    calls: list[int] = []
    with pytest.raises(PipelineCancelledError):
        executor.run(_CancelAfterExecuteStage(calls, cancellation_state), 5)
    assert calls == [5]
    record = executor.manifest["stages"]["cancel-after"]
    assert record["status"] == "cancelled"
    assert executor.manifest["status"] == "cancelled"
    assert not (tmp_path / "pipeline_artifacts" / "cancel-after.json").exists()


def test_ownership_loss_never_commits_or_rewrites_pipeline_state(tmp_path: Path) -> None:
    ownership_state = {"owned": True}
    context = PipelineContext(
        execution_id="fenced-run",
        job_id="fenced-job",
        run_id="fenced-run",
        input_path=tmp_path / "audio.wav",
        output_directory=tmp_path,
        logger=logging.getLogger("typed-pipeline-fence"),
        ownership_check=lambda: ownership_state["owned"],
    )
    executor = PipelineExecutor(
        context=context,
        manifest_path=tmp_path / "pipeline_manifest.json",
        artifacts_directory=tmp_path / "pipeline_artifacts",
        input_fingerprint="input-v1",
    )
    calls: list[int] = []

    with pytest.raises(PipelineOwnershipLostError):
        executor.run(_LoseOwnershipAfterExecuteStage(calls, ownership_state), 5)

    assert calls == [5]
    persisted = json.loads((tmp_path / "pipeline_manifest.json").read_text(encoding="utf-8"))
    assert persisted["status"] == "running"
    assert persisted["stages"]["ownership-after"]["status"] == "running"
    assert not (tmp_path / "pipeline_artifacts" / "ownership-after.json").exists()


def test_stage_progress_reaches_completion(tmp_path: Path) -> None:
    executor = _executor(tmp_path, execution_id="progress")
    executor.run(_CountingStage([]), 2)
    progress = executor.manifest["progress"]
    assert progress["current_stage"] == "counting"
    assert progress["state"] == "completed"
    executor.complete_run()
    assert executor.manifest["progress"]["overall_progress"] == 1.0


def test_stage_can_opt_out_of_full_plan_hash_invalidation(tmp_path: Path) -> None:
    from types import SimpleNamespace

    calls: list[int] = []
    first_context = _context(tmp_path, execution_id="plan-a")
    first_context = first_context.with_plan(SimpleNamespace(plan_hash="a", plan_version="1", resource_contract=None))  # type: ignore[arg-type]
    first = PipelineExecutor(
        context=first_context,
        manifest_path=tmp_path / "pipeline_manifest.json",
        artifacts_directory=tmp_path / "pipeline_artifacts",
        input_fingerprint="input-v1",
    )
    first.run(_PlanIndependentStage(calls), 7)

    second_context = _context(tmp_path, execution_id="plan-b")
    second_context = second_context.with_plan(SimpleNamespace(plan_hash="b", plan_version="2", resource_contract=None))  # type: ignore[arg-type]
    second = PipelineExecutor(
        context=second_context,
        manifest_path=tmp_path / "pipeline_manifest.json",
        artifacts_directory=tmp_path / "pipeline_artifacts",
        input_fingerprint="input-v1",
    )
    reused = second.run(_PlanIndependentStage(calls), 7)
    assert reused.reused is True
    assert calls == [7]


def test_assembly_uses_premerge_durations_for_confidence_weighting(tmp_path: Path) -> None:
    stage = TranscriptAssemblyStage()
    output = stage.execute(
        _context(tmp_path, execution_id="weighted-assembly"),
        AssemblyInput(
            segments=(
                TranscriptSegment(
                    id=1,
                    start=0.0,
                    end=1.0,
                    text="And.",
                    avg_logprob=-1.0,
                ),
                TranscriptSegment(
                    id=2,
                    start=1.1,
                    end=4.1,
                    text="then we continue.",
                    avg_logprob=-0.2,
                ),
            ),
            audio_duration_seconds=5.0,
        ),
    )
    assert len(output.assembled_segments) == 1
    assert output.assembled_segments[0].avg_logprob == pytest.approx(-0.4)


class _ExternalFileStage(JsonPipelineStage[int, str]):
    stage_id = "external-file"
    stage_version = "1"
    stage_label = "External file"

    def __init__(self, calls: list[int], output_path: Path) -> None:
        self.calls = calls
        self.output_path = output_path

    def fingerprint_payload(self, context: PipelineContext, stage_input: int) -> Any:
        return {"value": stage_input, "output_path": str(self.output_path)}

    def execute(self, context: PipelineContext, stage_input: int) -> str:
        self.calls.append(stage_input)
        self.output_path.write_text(str(stage_input), encoding="utf-8")
        return str(self.output_path)

    def encode(self, value: str) -> dict[str, Any]:
        return {"path": value}

    def decode(self, payload: dict[str, Any]) -> str:
        return str(payload["path"])

    def validate(self, value: str) -> None:
        if not Path(value).is_file():
            raise ValueError("referenced external file is missing")


def test_cancellation_before_stage_is_durable_in_manifest(tmp_path: Path) -> None:
    executor = _executor(tmp_path, execution_id="cancelled-before", cancelled=True)
    with pytest.raises(PipelineCancelledError):
        executor.run(_CountingStage([]), 1)

    payload = json.loads((tmp_path / "pipeline_manifest.json").read_text(encoding="utf-8"))
    assert payload["status"] == "cancelled"
    assert payload["stages"]["counting"]["status"] == "cancelled"
    assert payload["progress"]["state"] == "cancelled"
    assert payload["stages"]["counting"]["artifacts"] == []


def test_valid_cache_with_missing_external_output_is_recomputed(tmp_path: Path) -> None:
    calls: list[int] = []
    output_path = tmp_path / "external.txt"
    first = _executor(tmp_path, execution_id="external-1").run(
        _ExternalFileStage(calls, output_path),
        9,
    )
    assert first.reused is False
    output_path.unlink()

    second_executor = _executor(tmp_path, execution_id="external-2")
    second = second_executor.run(_ExternalFileStage(calls, output_path), 9)
    assert second.reused is False
    assert output_path.read_text(encoding="utf-8") == "9"
    assert calls == [9, 9]
    assert (
        "referenced external file is missing"
        in (second_executor.manifest["stages"]["external-file"]["cache_rejection"])
    )


def test_incompatible_pipeline_manifest_is_not_reused(tmp_path: Path) -> None:
    calls: list[int] = []
    _executor(tmp_path, execution_id="manifest-v1").run(_CountingStage(calls), 4)
    manifest_path = tmp_path / "pipeline_manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["pipeline_version"] = "future-incompatible-pipeline"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    executor = _executor(tmp_path, execution_id="manifest-v2")
    result = executor.run(_CountingStage(calls), 4)
    assert result.reused is False
    assert calls == [4, 4]
    assert executor.manifest["recovery"]["reason"] == "incompatible_manifest"


def test_corrupt_pipeline_manifest_is_quarantined_and_rebuilt(tmp_path: Path) -> None:
    manifest_path = tmp_path / "pipeline_manifest.json"
    manifest_path.write_text("{broken-json", encoding="utf-8")

    executor = _executor(tmp_path, execution_id="manifest-recovery")
    result = executor.run(_CountingStage([]), 3)
    assert result.value == 6
    assert executor.manifest["recovery"]["reason"] == "corrupt_manifest"
    quarantined = list(tmp_path.glob("pipeline_manifest.corrupt.*.json"))
    assert len(quarantined) == 1
    assert quarantined[0].read_text(encoding="utf-8") == "{broken-json"


def test_lineage_records_verified_artifact_hashes(tmp_path: Path) -> None:
    executor = _executor(tmp_path, execution_id="lineage")
    result = executor.run(_CountingStage([]), 6)
    assert result.artifacts
    edges = executor.manifest["lineage"]
    assert len(edges) == 1
    edge = edges[0]
    assert edge["parent_stage"] == "input"
    assert edge["parent_sha256"] == "input-v1"
    assert edge["child_stage"] == "counting"
    assert edge["child_sha256"] == result.artifacts[0].sha256
    assert edge["child_path"] == result.artifacts[0].path


def test_assembly_accepts_real_stage7_connector_boundaries(tmp_path: Path) -> None:
    stage = TranscriptAssemblyStage()
    segments = (
        TranscriptSegment(id=1, start=0.0, end=1.88, text="Hi, my name is Vitaly."),
        TranscriptSegment(id=2, start=1.88, end=4.08, text="I'm 20 years old."),
        TranscriptSegment(
            id=3,
            start=4.08,
            end=12.08,
            text="I'm Ukrainian, but now I live in Spain and I'm studying informational system and technologies",
        ),
        TranscriptSegment(
            id=4,
            start=13.24,
            end=17.68,
            text="my university. Also I'm a football player and.",
        ),
        TranscriptSegment(
            id=5,
            start=20.256,
            end=23.936,
            text="member of one volunteer organization.",
        ),
        TranscriptSegment(id=6, start=25.936, end=27.936, text="For me, this project is."),
        TranscriptSegment(
            id=7,
            start=28.96,
            end=39.04,
            text="like a huge opportunity to myself to improve my soft skills to improve my creativity that I can",
        ),
        TranscriptSegment(
            id=8,
            start=39.04,
            end=57.52,
            text="show my creativity to people not hide this inside of me because some ways it's difficult to show what you want to show.",
        ),
        TranscriptSegment(id=9, start=52.801, end=54.672, text="It's only on your mind."),
        TranscriptSegment(
            id=10,
            start=55.312,
            end=65.152,
            text="And I know that this project can help me with this and I can show this project my experience, my.",
        ),
        TranscriptSegment(
            id=11,
            start=66.016,
            end=69.776,
            text="experience in Spain with my volunteer organization.",
        ),
        TranscriptSegment(id=12, start=71.216, end=72.416, text="So, uh."),
        TranscriptSegment(
            id=13,
            start=74.368,
            end=91.648,
            text="For me, it's really good one opportunity to improve my creativity, improve my soft skills and to grow up with another guys who can.",
        ),
        TranscriptSegment(
            id=14,
            start=93.184,
            end=96.544,
            text="help me and I can help them.",
        ),
        TranscriptSegment(
            id=15,
            start=96.544,
            end=100.384,
            text="That's what I want to tell you.",
        ),
    )

    output = stage.execute(
        _context(tmp_path, execution_id="real-stage7-assembly"),
        AssemblyInput(segments=segments, audio_duration_seconds=101.705),
    )

    stage.validate(output)
    assembled_text = " ".join(segment.text for segment in output.assembled_segments)
    assert "technologies my university" in assembled_text
    assert "football player and member" in assembled_text
    assert "project is like a huge opportunity" in assembled_text
    assert "my experience, my experience" in assembled_text
    assert "guys who can help me" in assembled_text
    assert "and." not in assembled_text
    assert "is." not in assembled_text
    assert "my." not in assembled_text
    assert "can." not in assembled_text
    assert output.removed_boundary_punctuation == 4
    assert output.warnings == []


def test_assembly_cache_version_changes_for_boundary_policy() -> None:
    assert TranscriptAssemblyStage.stage_version == "3"


@pytest.mark.parametrize(
    ("parts", "expected_suffix"),
    (
        (("core", "asr_orchestrator.py"), "app/core/asr_orchestrator.py"),
        (("core", "micro_rescue.py"), "app/core/micro_rescue.py"),
        (("repair", "policy.py"), "app/repair/policy.py"),
        (("repair", "coordinator.py"), "app/repair/coordinator.py"),
    ),
)
def test_runner_implementation_source_paths_are_resolved_from_app_root(
    parts: tuple[str, ...],
    expected_suffix: str,
) -> None:
    path = _source_path(*parts)
    assert path.is_file()
    assert path.as_posix().endswith(expected_suffix)
