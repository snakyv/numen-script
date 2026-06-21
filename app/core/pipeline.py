from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from app.asr.model_manager import build_asr_engine
from app.core.config import AppConfig
from app.core.models import TranscriptResult, TranscriptSegment
from app.core.runtime import resolve_runtime_settings
from app.diarization.pyannote_diarizer import PyannoteDiarizer
from app.diarization.speaker_assignment import assign_speakers
from app.export.exporters import export_all, export_txt, export_txt_with_timestamps
from app.media.chunker import build_chunk_plan
from app.media.decoder import extract_audio_chunk, human_duration, remove_directory_silent, remove_file_silent
from app.media.file_utils import build_output_paths, detect_media_kind, ensure_directory, sanitize_filename
from app.media.probe import analyze_audio_quality, check_ffmpeg, get_media_duration_seconds
from app.postprocess.corrections import CorrectionDictionary, build_initial_prompt, load_vocabulary
from app.postprocess.quality_checker import add_quality_flags, result_quality_summary
from app.postprocess.summarizer import build_summary
from app.postprocess.text_normalizer import normalize_segments_text
from app.storage.checkpoints import checkpoint_path, load_checkpoint, save_checkpoint
from app.storage.manifest import ManifestStore, now_utc_iso
from app.vad.speech_windows import detect_speech_windows


class LocalTranscriber:
    def __init__(self, config: AppConfig, logger: logging.Logger) -> None:
        self.config = config
        self.config.validate()
        self.logger = logger
        self.runtime = resolve_runtime_settings(config, logger)
        vocabulary = load_vocabulary(config.vocabulary_files)
        # Vocabulary is used as an initial prompt. We create a cloned config-like value by assignment intentionally:
        self.initial_prompt = build_initial_prompt(config.initial_prompt, vocabulary)
        self.runtime.initial_prompt = self.initial_prompt
        self.corrections = CorrectionDictionary.from_json(config.correction_dict)
        self.engine = build_asr_engine(self.runtime, config, logger)

    @staticmethod
    def _deduplicate_segments(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
        segments = sorted(segments, key=lambda s: (s.start, s.end))
        result: list[TranscriptSegment] = []
        previous_text = ""
        for seg in segments:
            text = seg.text.strip()
            if not text:
                continue
            if result and abs(seg.start - result[-1].start) < 0.5 and text == previous_text:
                continue
            if result and seg.start < result[-1].end and text == previous_text:
                continue
            result.append(seg)
            previous_text = text
        for idx, seg in enumerate(result, start=1):
            seg.id = idx
        return result

    def _reset_output_state(self, paths) -> None:
        remove_directory_silent(paths.checkpoints_dir)
        ensure_directory(paths.checkpoints_dir)
        for path in (
            paths.manifest_path,
            paths.partial_txt_path,
            paths.partial_txt_timestamps_path,
            paths.txt_path,
            paths.txt_timestamps_path,
            paths.srt_path,
            paths.vtt_path,
            paths.ass_path,
            paths.csv_path,
            paths.json_path,
            paths.markdown_path,
            paths.html_path,
            paths.lrc_path,
            paths.docx_path,
        ):
            remove_file_silent(path)

    def _build_partial_result(self, input_file: Path, total_duration: float, segments: list[TranscriptSegment], detected_language: str | None, language_probability: float | None, audio_quality) -> TranscriptResult:
        return TranscriptResult(
            input_file=str(input_file),
            source_stem=input_file.stem,
            total_duration=total_duration,
            detected_language=detected_language or self.runtime.language,
            language_probability=language_probability,
            profile_name=self.runtime.profile_name,
            model_size=self.runtime.model_size,
            device=self.runtime.device,
            compute_type=self.runtime.compute_type,
            segments=self._deduplicate_segments(segments),
            settings={**self.runtime.to_dict(), "sample_rate": self.config.sample_rate, "quality_summary": result_quality_summary(segments)},
            created_at_utc=now_utc_iso(),
            audio_quality=audio_quality,
            summary=None,
        )

    def transcribe_file(self, input_file: Path) -> tuple[TranscriptResult, dict[str, Path]]:
        check_ffmpeg()
        total_duration = get_media_duration_seconds(input_file)
        media_kind = detect_media_kind(input_file)
        paths = build_output_paths(self.config.output_dir, input_file)
        temp_root = ensure_directory(self.config.temp_dir / sanitize_filename(input_file.stem))
        audio_quality = analyze_audio_quality(input_file, total_duration)
        chunk_plan = build_chunk_plan(total_duration, self.runtime.chunk_length_seconds, self.runtime.chunk_overlap_seconds)

        safe_input_display = input_file.name if self.config.privacy_mode else str(input_file)
        self.logger.info("Input: %s", safe_input_display)
        self.logger.info("Kind=%s duration=%s chunks=%d output=%s", media_kind, human_duration(total_duration), len(chunk_plan), paths.base_dir)

        store = ManifestStore(paths.manifest_path)
        all_segments: list[TranscriptSegment] = []
        first_language: str | None = None
        first_language_probability: float | None = None
        speech_windows_total = 0
        speech_duration_total = 0.0
        start_idx = 0

        if self.config.resume and paths.manifest_path.exists():
            manifest = store.load()
            for entry in manifest.get("chunks", []):
                if entry.get("status") != "done":
                    break
                cp = checkpoint_path(paths.checkpoints_dir, int(entry["index"]))
                if not cp.exists():
                    break
                payload = load_checkpoint(cp)
                for data in payload.get("segments", []):
                    all_segments.append(_segment_from_dict(data))
                speech_windows_total += int(payload.get("speech_windows_count", 0) or 0)
                speech_duration_total += float(payload.get("speech_duration", 0.0) or 0.0)
                if first_language is None and payload.get("detected_language"):
                    first_language = payload.get("detected_language")
                    first_language_probability = payload.get("language_probability")
                start_idx = int(entry["index"]) + 1
            self.logger.info("Resume: starting from chunk %d", start_idx)
        else:
            self._reset_output_state(paths)
            manifest = store.create(
                input_file=input_file,
                total_duration=total_duration,
                runtime=self.runtime.to_dict(),
                chunks=[
                    {
                        "index": c.index,
                        "start": c.start,
                        "duration": c.duration,
                        "drop_overlap_before": c.drop_overlap_before,
                        "status": "pending",
                        "segment_count": 0,
                        "speech_windows_count": 0,
                        "speech_duration": 0.0,
                        "error": None,
                    }
                    for c in chunk_plan
                ],
            )

        try:
            for idx in range(start_idx, len(chunk_plan)):
                chunk = chunk_plan[idx]
                chunk_file = temp_root / f"chunk_{chunk.index:04d}.wav"
                self.logger.info("Chunk %d/%d start=%s duration=%s", idx + 1, len(chunk_plan), human_duration(chunk.start), human_duration(chunk.duration))
                manifest["chunks"][idx]["status"] = "running"
                store.save(manifest)

                try:
                    extract_audio_chunk(
                        input_file,
                        chunk_file,
                        chunk.start,
                        chunk.duration,
                        self.config.sample_rate,
                        audio_enhance=self.config.audio_enhance,
                        normalize_audio=self.config.normalize_audio,
                        remove_silence=self.config.remove_silence,
                    )
                    speech_count, speech_duration = detect_speech_windows(chunk_file, self.runtime, self.config.sample_rate)
                    segments, detected_language, language_probability, _stats = self.engine.transcribe_chunk(
                        chunk_file,
                        chunk_start_seconds=chunk.start,
                        drop_overlap_before=chunk.drop_overlap_before,
                    )
                    segments = normalize_segments_text(segments)
                    segments = self.corrections.apply_to_segments(segments)
                    segments = add_quality_flags(segments)

                    if detected_language and first_language is None:
                        first_language = detected_language
                        first_language_probability = language_probability
                    all_segments.extend(segments)
                    speech_windows_total += speech_count
                    speech_duration_total += speech_duration

                    save_checkpoint(
                        checkpoint_path(paths.checkpoints_dir, chunk.index),
                        status="done",
                        segments=segments,
                        detected_language=detected_language,
                        language_probability=language_probability,
                        speech_windows_count=speech_count,
                        speech_duration=speech_duration,
                    )
                    entry = manifest["chunks"][idx]
                    entry.update({
                        "status": "done",
                        "segment_count": len(segments),
                        "speech_windows_count": speech_count,
                        "speech_duration": round(speech_duration, 3),
                        "error": None,
                    })
                    store.save(manifest)

                    partial = self._build_partial_result(input_file, total_duration, all_segments, first_language, first_language_probability, audio_quality)
                    export_txt(partial, paths.partial_txt_path)
                    export_txt_with_timestamps(partial, paths.partial_txt_timestamps_path)
                except Exception as exc:
                    manifest["chunks"][idx]["status"] = "failed"
                    manifest["chunks"][idx]["error"] = str(exc)
                    manifest["status"] = "failed"
                    manifest["last_error"] = str(exc)
                    store.save(manifest)
                    raise
                finally:
                    if self.config.privacy_mode:
                        remove_file_silent(chunk_file)

            merged_segments = self._deduplicate_segments(all_segments)

            if self.config.diarize:
                diarizer = PyannoteDiarizer(self.config.hf_token)
                turns = diarizer.diarize(input_file, min_speakers=self.config.min_speakers, max_speakers=self.config.max_speakers)
                merged_segments = assign_speakers(merged_segments, turns)

            summary_payload = None
            if self.config.summary or self.config.chapters or self.config.action_items or self.config.keywords:
                summary_payload = build_summary(
                    merged_segments,
                    need_chapters=self.config.chapters,
                    need_actions=self.config.action_items,
                    need_keywords=self.config.keywords,
                )

            result = TranscriptResult(
                input_file=str(input_file),
                source_stem=input_file.stem,
                total_duration=total_duration,
                detected_language=first_language or self.runtime.language,
                language_probability=first_language_probability,
                profile_name=self.runtime.profile_name,
                model_size=self.runtime.model_size,
                device=self.runtime.device,
                compute_type=self.runtime.compute_type,
                segments=merged_segments,
                settings={
                    **self.runtime.to_dict(),
                    "sample_rate": self.config.sample_rate,
                    "speech_windows_total": speech_windows_total,
                    "speech_duration_after_vad_total_seconds": round(speech_duration_total, 3),
                    "quality_summary": result_quality_summary(merged_segments),
                    "manifest_path": str(paths.manifest_path),
                },
                created_at_utc=now_utc_iso(),
                audio_quality=audio_quality,
                summary=summary_payload,
            )
            saved = export_all(result, paths, self.config)
            manifest["status"] = "done"
            manifest["last_error"] = None
            manifest["final_files"] = {k: str(v) for k, v in saved.items()}
            store.save(manifest)
            return result, saved
        finally:
            if self.config.privacy_mode:
                remove_directory_silent(temp_root)


def _segment_from_dict(data: dict[str, Any]) -> TranscriptSegment:
    from app.core.models import TranscriptWord

    words = [
        TranscriptWord(
            start=float(w["start"]),
            end=float(w["end"]),
            word=str(w["word"]),
            probability=None if w.get("probability") is None else float(w["probability"]),
        )
        for w in data.get("words", [])
    ]
    return TranscriptSegment(
        id=int(data.get("id", 0)),
        start=float(data["start"]),
        end=float(data["end"]),
        text=str(data.get("text", "")),
        speaker=data.get("speaker"),
        avg_logprob=None if data.get("avg_logprob") is None else float(data["avg_logprob"]),
        no_speech_prob=None if data.get("no_speech_prob") is None else float(data["no_speech_prob"]),
        compression_ratio=None if data.get("compression_ratio") is None else float(data["compression_ratio"]),
        words=words,
        quality_flags=list(data.get("quality_flags", [])),
    )
