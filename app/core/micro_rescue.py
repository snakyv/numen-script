from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import Any

import numpy as np

from app.core.config import AppConfig
from app.core.models import (
    ASRDecodeOptions,
    ChunkQualityAudioFeatures,
    MicroRescueBudget,
    MicroRescueCandidate,
    MicroRescueDecision,
    MicroRescueReport,
    TargetLanguagePolicy,
    TranscriptSegment,
)
from app.media.decoder import slice_audio_array
from app.postprocess.quality_checker import (
    add_quality_flags,
    build_target_language_policy,
    dominant_script,
    evaluate_chunk_quality,
    evaluate_micro_rescue_candidate,
    segment_risk_score,
)
from app.postprocess.text_normalizer import normalize_segments_text


class MicroRescueController:
    """Selective segment-level rescue for Realtime Quality Cascade v3.

    The controller is deliberately surgical:

    * it only works on already decoded full-audio NumPy arrays;
    * it slices suspicious segment windows by sample index, with no FFmpeg;
    * it never changes a segment's absolute start/end timestamps;
    * it replaces text only when the rescue decode is objectively better;
    * it is capped by a strict job-level budget.
    """

    def __init__(self, *, engine, config: AppConfig, logger: logging.Logger) -> None:
        self.engine = engine
        self.config = config
        self.logger = logger

    def build_budget(self) -> MicroRescueBudget:
        return MicroRescueBudget(
            max_rescues_per_job=max(0, int(getattr(self.config, "realtime_max_micro_rescues_per_job", 2) or 0)),
            max_total_audio_seconds=max(0.0, float(getattr(self.config, "realtime_max_micro_rescue_seconds_total", 8.0) or 0.0)),
            max_segment_seconds=max(0.25, float(getattr(self.config, "realtime_max_micro_rescue_segment_seconds", 4.5) or 4.5)),
        )

    def run(
        self,
        *,
        audio: np.ndarray | None,
        sample_rate: int,
        segments: list[TranscriptSegment],
        file_language: str | None,
        language_probability: float | None,
        budget: MicroRescueBudget | None = None,
    ) -> tuple[list[TranscriptSegment], MicroRescueReport]:
        started = time.perf_counter()
        policy = build_target_language_policy(file_language, language_probability)
        active_budget = budget or self.build_budget()
        enabled = bool(getattr(self.config, "realtime_micro_rescue", True))

        report = MicroRescueReport(
            enabled=enabled and audio is not None and policy.enabled,
            budget=active_budget.to_dict(),
            target_language_policy=policy.to_dict(),
        )

        if not report.enabled:
            report.skipped = len(segments)
            report.seconds_total = time.perf_counter() - started
            return segments, report

        candidates = self._select_candidates(segments, policy, active_budget)
        report.candidates = len(candidates)
        if not candidates:
            report.skipped = len(segments)
            report.seconds_total = time.perf_counter() - started
            return segments, report

        by_id: dict[int, MicroRescueDecision] = {}
        for candidate in candidates:
            segment = self._find_segment(segments, candidate.segment_id)
            if segment is None:
                report.skipped += 1
                continue
            if not active_budget.allow(candidate.duration):
                decision = MicroRescueDecision(
                    segment_id=candidate.segment_id,
                    status="skipped",
                    original_text=candidate.text,
                    reason="micro_rescue_budget_exhausted",
                    candidate=candidate,
                )
                by_id[candidate.segment_id] = decision
                report.skipped += 1
                report.items.append(decision.to_dict())
                continue

            decision = self._attempt_rescue(
                audio=audio,
                sample_rate=sample_rate,
                segment=segment,
                candidate=candidate,
                policy=policy,
            )
            active_budget.consume(candidate.duration)
            report.attempted += 1
            report.inference_seconds += decision.inference_seconds
            by_id[candidate.segment_id] = decision

            match decision.status:
                case "improved":
                    report.replaced += 1
                case "dropped":
                    report.dropped += 1
                case "rejected":
                    report.rejected += 1
                case _:
                    report.skipped += 1
            report.items.append(decision.to_dict())

        updated: list[TranscriptSegment] = []
        for segment in segments:
            decision = by_id.get(segment.id)
            if decision is None:
                updated.append(segment)
                continue
            if decision.status == "dropped":
                continue
            if decision.status == "improved" and decision.rescue_text:
                updated.append(self._replace_text_preserving_time(segment, decision))
            else:
                segment.quality_flags = sorted(set(segment.quality_flags + ["micro_rescue_rejected"]))
                updated.append(segment)

        # Keep IDs stable and deterministic after potential drops.
        for idx, segment in enumerate(updated, start=1):
            segment.id = idx

        report.budget = active_budget.to_dict()
        report.seconds_total = time.perf_counter() - started
        return updated, report

    def _select_candidates(
        self,
        segments: list[TranscriptSegment],
        policy: TargetLanguagePolicy,
        budget: MicroRescueBudget,
    ) -> list[MicroRescueCandidate]:
        candidates: list[MicroRescueCandidate] = []
        for segment in segments:
            candidate = evaluate_micro_rescue_candidate(
                segment,
                policy,
                max_segment_seconds=budget.max_segment_seconds,
            )
            if candidate is not None:
                candidates.append(candidate)
        candidates.sort(key=lambda item: (item.risk_score, -item.duration), reverse=True)
        return candidates[: max(0, budget.max_rescues_per_job)]

    @staticmethod
    def _find_segment(segments: list[TranscriptSegment], segment_id: int) -> TranscriptSegment | None:
        return next((segment for segment in segments if segment.id == segment_id), None)

    def _attempt_rescue(
        self,
        *,
        audio: np.ndarray,
        sample_rate: int,
        segment: TranscriptSegment,
        candidate: MicroRescueCandidate,
        policy: TargetLanguagePolicy,
    ) -> MicroRescueDecision:
        rescue_start = max(0.0, segment.start - float(getattr(self.config, "realtime_micro_rescue_padding_before_seconds", 0.25) or 0.25))
        rescue_end = segment.end + float(getattr(self.config, "realtime_micro_rescue_padding_after_seconds", 0.35) or 0.35)
        rescue_duration = max(0.25, rescue_end - rescue_start)
        inference_started = time.perf_counter()

        decision = MicroRescueDecision(
            segment_id=segment.id,
            status="rejected",
            original_text=segment.text,
            reason="not_better",
            original_avg_logprob=segment.avg_logprob,
            original_no_speech_prob=segment.no_speech_prob,
            candidate=candidate,
        )

        try:
            audio_slice = slice_audio_array(
                audio,
                start_seconds=rescue_start,
                duration_seconds=rescue_duration,
                sample_rate=sample_rate,
            )
            rescue_segments, rescue_language, rescue_probability, stats = self.engine.transcribe_chunk(
                audio_slice,
                chunk_start_seconds=rescue_start,
                drop_overlap_before=0.0,
                decode_options=ASRDecodeOptions(
                    strategy_name="micro_rescue_language_locked",
                    temperature=float(getattr(self.config, "realtime_micro_rescue_temperature", 0.0) or 0.0),
                    beam_size=max(1, int(getattr(self.config, "realtime_micro_rescue_beam_size", 2) or 2)),
                    best_of=max(1, int(getattr(self.config, "realtime_micro_rescue_best_of", 1) or 1)),
                    patience=1.0,
                    condition_on_previous_text=False,
                    initial_prompt=None,
                    vad_filter=True,
                    language=policy.file_language,
                ),
            )
            decision.inference_seconds = float(stats.get("inference_seconds", 0.0) or (time.perf_counter() - inference_started))
            decision.rescue_language = rescue_language
            decision.rescue_language_probability = rescue_probability

            rescue_segments = normalize_segments_text(rescue_segments)
            rescue_segments = add_quality_flags(rescue_segments)
            rescue_segments = [item for item in rescue_segments if item.text and item.text.strip()]

            rescue_text = " ".join(item.text.strip() for item in rescue_segments if item.text.strip()).strip()
            decision.rescue_text = rescue_text or None

            if not rescue_segments or not rescue_text:
                if self._is_probable_silence_hallucination(segment, candidate):
                    decision.status = "dropped"
                    decision.reason = "empty_rescue_confirmed_probable_silence_hallucination"
                else:
                    decision.status = "rejected"
                    decision.reason = "empty_rescue_result"
                return decision

            rescue_decision = evaluate_chunk_quality(
                rescue_segments,
                ChunkQualityAudioFeatures(
                    chunk_index=0,
                    total_chunks=1,
                    chunk_start=rescue_start,
                    chunk_duration=rescue_duration,
                    speech_window_count=1,
                    speech_duration=segment.duration,
                    expected_language=policy.file_language,
                    detected_language=rescue_language,
                    language_probability=rescue_probability,
                    source="micro_rescue",
                ),
            )

            rescue_avg = rescue_decision.avg_logprob
            rescue_no_speech = rescue_decision.no_speech_prob
            decision.rescue_avg_logprob = rescue_avg
            decision.rescue_no_speech_prob = rescue_no_speech

            if self._accept_rescue(segment, rescue_text, rescue_avg, rescue_no_speech, rescue_language, policy, rescue_decision.score):
                decision.status = "improved"
                decision.reason = "language_locked_rescue_improved_quality"
            else:
                decision.status = "rejected"
                decision.reason = "rescue_not_clearly_better"
            return decision
        except Exception as exc:
            decision.inference_seconds = time.perf_counter() - inference_started
            decision.status = "rejected"
            decision.reason = f"micro_rescue_failed: {exc}"
            self.logger.debug("Micro-rescue failed for segment %s", segment.id, exc_info=True)
            return decision

    def _accept_rescue(
        self,
        original: TranscriptSegment,
        rescue_text: str,
        rescue_avg_logprob: float | None,
        rescue_no_speech_prob: float | None,
        rescue_language: str | None,
        policy: TargetLanguagePolicy,
        rescue_score: int,
    ) -> bool:
        if not rescue_text.strip():
            return False

        rescue_script = dominant_script(rescue_text)
        if policy.expected_scripts and rescue_script and rescue_script not in set(policy.expected_scripts):
            return False

        # The language is forced in the decode options, but keep the check for
        # engine/version consistency and future non-Whisper engines.
        if policy.file_language and rescue_language and rescue_language.lower() not in {policy.file_language.lower(), "auto"}:
            return False

        original_avg = original.avg_logprob
        original_no_speech = original.no_speech_prob
        avg_better = rescue_avg_logprob is not None and (original_avg is None or rescue_avg_logprob >= original_avg + 0.05)
        silence_better = rescue_no_speech_prob is not None and (original_no_speech is None or rescue_no_speech_prob <= original_no_speech - 0.03)

        original_risk = segment_risk_score(original)
        score_improvement = rescue_score - max(0, 100 - original_risk)
        min_score_improvement = max(0, int(getattr(self.config, "realtime_micro_rescue_min_score_improvement", 8) or 8))

        return avg_better and silence_better and (score_improvement >= min_score_improvement or original_risk >= 9)

    @staticmethod
    def _is_probable_silence_hallucination(segment: TranscriptSegment, candidate: MicroRescueCandidate) -> bool:
        flags = set(segment.quality_flags)
        if "silence_drop_candidate" in flags or "possible_no_speech_hallucination" in flags:
            return True
        if segment.no_speech_prob is not None and segment.no_speech_prob >= 0.62 and segment.avg_logprob is not None and segment.avg_logprob < -0.9:
            return True
        return candidate.risk_score >= 14 and (segment.no_speech_prob or 0.0) >= 0.55

    @staticmethod
    def _replace_text_preserving_time(segment: TranscriptSegment, decision: MicroRescueDecision) -> TranscriptSegment:
        replacement = replace(
            segment,
            text=decision.rescue_text or segment.text,
            avg_logprob=decision.rescue_avg_logprob if decision.rescue_avg_logprob is not None else segment.avg_logprob,
            no_speech_prob=decision.rescue_no_speech_prob if decision.rescue_no_speech_prob is not None else segment.no_speech_prob,
            words=[],
        )
        replacement.quality_flags = sorted(
            (set(segment.quality_flags) - {"language_drift_risk", "orchestrator_review", "micro_rescue_candidate", "micro_rescue_rejected"})
            | {"micro_rescue_improved"}
        )
        return replacement
