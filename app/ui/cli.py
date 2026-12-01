from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from app.api.server import run_server
from app.asr.model_lifecycle import ASRRuntimeService, RuntimePreparationError
from app.core.config import ENGINE_NAMES, PROFILE_NAMES, AppConfig, iter_profile_descriptions
from app.core.exceptions import MediaError
from app.core.pipeline import LocalTranscriber
from app.core.resource_contract import ResourceUnavailableError
from app.evaluation.benchmark_runner import BenchmarkMatrix, BenchmarkRunner
from app.evaluation.cli import add_evaluate_parser, run_evaluate_command
from app.evaluation.qualification import QualificationPolicyError
from app.media.file_utils import iter_media_files, validate_input_file
from app.media.probe import inspect_media
from app.ml.residency import ModelAdmissionError
from app.storage.retention import cleanup_old_outputs, cleanup_old_temp_files
from app.ui.logger import setup_logger
from app.worker.local_worker import run_local_worker

DEFAULT_BENCHMARK_PROFILES = ("draft", "balanced", "max_quality")


def str_to_bool(value: str) -> bool:
    normalized = value.strip().lower()

    if normalized in {"1", "true", "yes", "y", "on"}:
        return True

    if normalized in {"0", "false", "no", "n", "off"}:
        return False

    raise argparse.ArgumentTypeError("Ожидается true/false.")


def add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--profile", choices=PROFILE_NAMES)
    parser.add_argument("--resume", action="store_true", default=None)
    parser.add_argument("--output-dir")
    parser.add_argument("--log-dir")
    parser.add_argument("--temp-dir")
    parser.add_argument("--job-db-path")
    parser.add_argument("--max-upload-bytes", type=int)
    parser.add_argument("--max-media-duration-seconds", type=int)
    parser.add_argument("--language", help="auto, ru, uk, en, ...")
    parser.add_argument("--model", dest="model_size")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--compute-type")
    parser.add_argument("--engine", choices=ENGINE_NAMES)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--beam-size", type=int)
    parser.add_argument("--best-of", type=int)
    parser.add_argument("--patience", type=float)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--vad-filter", type=str_to_bool, nargs="?", const=True)
    parser.add_argument("--vad-min-silence-duration-ms", type=int)
    parser.add_argument("--vad-threshold", type=float)
    parser.add_argument("--vad-min-speech-duration-ms", type=int)
    parser.add_argument("--vad-max-speech-duration-s", type=float)
    parser.add_argument("--vad-speech-pad-ms", type=int)
    parser.add_argument("--chunk-length-seconds", type=int)
    parser.add_argument("--chunk-overlap-seconds", type=int)
    parser.add_argument("--word-timestamps", type=str_to_bool, nargs="?", const=True)
    parser.add_argument("--condition-on-previous-text", type=str_to_bool, nargs="?", const=True)
    parser.add_argument("--initial-prompt")
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--model-cache-max-items", type=int)
    parser.add_argument("--gpu-slot-lock", dest="gpu_slot_lock_enabled", type=str_to_bool, nargs="?", const=True)
    parser.add_argument("--gpu-slot-lock-timeout-seconds", type=float)
    parser.add_argument("--sample-rate", type=int)
    parser.add_argument("--audio-enhance", action="store_true", default=None)
    parser.add_argument("--normalize-audio", action="store_true", default=None)
    parser.add_argument("--remove-silence", action="store_true", default=None)
    parser.add_argument("--privacy-mode", action="store_true", default=None)
    parser.add_argument("--vocabulary-files", nargs="*", default=None)
    parser.add_argument("--correction-dict")
    parser.add_argument("--diarize", action="store_true", default=None)
    parser.add_argument("--min-speakers", type=int)
    parser.add_argument("--max-speakers", type=int)
    parser.add_argument("--align-words", action="store_true", default=None)
    parser.add_argument("--summary", action="store_true", default=None)
    parser.add_argument("--chapters", action="store_true", default=None)
    parser.add_argument("--action-items", action="store_true", default=None)
    parser.add_argument("--keywords", action="store_true", default=None)
    parser.add_argument("--hf-token")

    parser.add_argument("--smart-audio-prep", type=str_to_bool, nargs="?", const=True)
    parser.add_argument("--create-browser-preview", type=str_to_bool, nargs="?", const=True)
    parser.add_argument("--confidence-retry", type=str_to_bool, nargs="?", const=True)
    parser.add_argument("--confidence-retry-max-segments", type=int)
    parser.add_argument("--confidence-retry-padding-seconds", type=float)
    parser.add_argument("--confidence-retry-min-improvement", type=int)
    parser.add_argument("--confidence-retry-beam-size", type=int)
    parser.add_argument("--realtime-quality-cascade", type=str_to_bool, nargs="?", const=True)
    parser.add_argument("--realtime-target-rtf", type=float)
    parser.add_argument("--realtime-in-memory-chunks", type=str_to_bool, nargs="?", const=True)
    parser.add_argument("--realtime-throttle-after-chunks", type=int)
    parser.add_argument("--dynamic-language-policy", type=str_to_bool, nargs="?", const=True)
    parser.add_argument("--language-window-size", type=int)
    parser.add_argument("--language-window-min-probability", type=float)
    parser.add_argument("--job-gc-enabled", type=str_to_bool, nargs="?", const=True)
    parser.add_argument("--job-gc-interval-seconds", type=float)
    parser.add_argument("--job-gc-pending-min-age-seconds", type=float)

    for export in [
        "txt",
        "txt-timestamps",
        "srt",
        "vtt",
        "ass",
        "csv",
        "json",
        "markdown",
        "html",
        "lrc",
        "docx",
    ]:
        dest = "export_" + export.replace("-", "_")
        parser.add_argument(
            f"--export-{export}",
            dest=dest,
            type=str_to_bool,
            nargs="?",
            const=True,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Numen Script — local-first professional audio transcription."
    )

    sub = parser.add_subparsers(dest="command", required=True)

    transcribe = sub.add_parser("transcribe", help="Распознать один файл")
    transcribe.add_argument("input_file")
    add_common_options(transcribe)

    batch = sub.add_parser("batch", help="Распознать все медиафайлы в папке")
    batch.add_argument("input_dir")
    batch.add_argument("--recursive", action="store_true")
    add_common_options(batch)

    sub.add_parser("profiles", help="Показать профили")

    inspect = sub.add_parser("inspect", help="Показать FFprobe-информацию")
    inspect.add_argument("input_file")

    benchmark = sub.add_parser(
        "benchmark",
        help="Запустить WER/CER/RTF benchmark для одного аудио/видео файла",
    )
    benchmark.add_argument(
        "input_file",
        help="Аудио/видео файл, который нужно протестировать.",
    )
    benchmark.add_argument(
        "--reference",
        default=None,
        help="Эталонный transcript в .txt или .json. Если не указан, будет performance-only benchmark.",
    )
    benchmark.add_argument(
        "--output",
        default=None,
        help="Куда сохранить benchmark JSON. Если не указано, отчёт сохранится рядом с manifest задачи.",
    )
    benchmark.add_argument(
        "--profiles",
        nargs="+",
        choices=PROFILE_NAMES,
        default=None,
        help="Профили для сравнения. По умолчанию: draft balanced max_quality.",
    )
    benchmark.add_argument(
        "--no-compare-prepared-audio",
        action="store_true",
        help="Не сравнивать smart_audio_prep on/off, использовать текущую настройку конфигурации.",
    )
    benchmark.add_argument(
        "--no-compare-retry",
        action="store_true",
        help="Не сравнивать confidence_retry on/off, использовать текущую настройку конфигурации.",
    )
    benchmark.add_argument(
        "--compare-cpu-fast-path",
        action="store_true",
        help=(
            "Запустить парные CPU_ADAPTIVE_FAST_PATH=off/on кейсы и сформировать "
            "speed/WER/hallucination gate."
        ),
    )
    benchmark.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Модели для A/B-сравнения, например: medium large-v3-turbo.",
    )
    add_common_options(benchmark)

    add_evaluate_parser(sub, add_common_options)

    server = sub.add_parser("server", help="Запустить FastAPI server")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8000)
    server.add_argument(
        "--no-embedded-worker",
        action="store_true",
        help="Не запускать встроенный worker; queued jobs должен обрабатывать отдельный worker-процесс.",
    )
    server.add_argument(
        "--preload-model",
        dest="asr_model_preload",
        action="store_true",
        default=None,
        help="Подготовить одну явно определённую модель в фоне при запуске server.",
    )
    server.add_argument(
        "--strict-runtime",
        dest="asr_preflight_strict",
        action="store_true",
        default=None,
        help="Не считать /health/ready успешным, пока модель не загружена.",
    )
    server.add_argument(
        "--no-runtime-preflight",
        dest="asr_preflight_enabled",
        action="store_false",
        default=None,
        help="Отключить product runtime preflight (не рекомендуется).",
    )
    add_common_options(server)

    doctor = sub.add_parser("doctor", help="Проверить готовность production ASR runtime")
    doctor.add_argument(
        "--deep",
        action="store_true",
        help="Загрузить выбранную модель; может потребоваться скачивание.",
    )
    doctor.add_argument(
        "--audio",
        default=None,
        help="Выполнить полный deep smoke на указанном аудио/видео файле.",
    )
    doctor.add_argument("--json", action="store_true", help="Вывести машинно-читаемый JSON.")
    add_common_options(doctor)

    prepare_model = sub.add_parser(
        "prepare-model",
        help="Скачать, проверить и загрузить одну детерминированную ASR-модель",
    )
    prepare_model.add_argument(
        "--json",
        action="store_true",
        help="Вывести машинно-читаемый JSON.",
    )
    add_common_options(prepare_model)

    worker = sub.add_parser("worker", help="Запустить локальный SQLite worker для queued jobs")
    worker.add_argument(
        "--worker-id",
        default=None,
        help="Stable worker name. If omitted, a unique process-scoped ID is generated.",
    )
    worker.add_argument("--poll-interval", type=float, default=2.0)
    worker.add_argument("--stale-timeout-seconds", type=int, default=6 * 60 * 60)
    worker.add_argument("--once", action="store_true")
    add_common_options(worker)

    clean = sub.add_parser("clean", help="Очистить старые temp/output файлы по retention policy")
    clean.add_argument("--temp-hours", type=int, default=48)
    clean.add_argument("--outputs-days", type=int, default=7)
    add_common_options(clean)

    clean_cache = sub.add_parser("clean-cache", help="Legacy: очистить временную папку полностью")
    clean_cache.add_argument("--temp-dir", default=".temp")

    return parser


def _config_from_args(args: argparse.Namespace) -> AppConfig:
    config = AppConfig.from_env().merged_with_namespace(args)
    config.validate()
    return config


def _print_saved(saved: dict[str, Path]) -> None:
    print("\nСохранено:")

    for kind, path in saved.items():
        print(f"  {kind}: {path}")


def _format_metric(value: float | int | None, *, digits: int = 4) -> str:
    if value is None:
        return "n/a"

    if isinstance(value, int):
        return str(value)

    return f"{value:.{digits}f}"


def _print_benchmark_summary(report, output_path: Path | None) -> None:
    print("\nBenchmark completed.")

    if output_path is not None:
        print(f"Report: {output_path}")

    best_by_wer = report.best_by_wer()
    best_by_rtf = report.best_by_rtf()

    if best_by_wer is not None:
        print(
            "Best by WER: "
            f"{best_by_wer.name} "
            f"(WER={_format_metric(best_by_wer.wer)}, CER={_format_metric(best_by_wer.cer)})"
        )

    if best_by_rtf is not None:
        print(
            "Best by speed: "
            f"{best_by_rtf.name} "
            f"(RTF={_format_metric(best_by_rtf.rtf, digits=6)})"
        )

    print("\nCases:")

    for case in report.cases:
        print(
            "  "
            f"{case.name} | "
            f"profile={case.profile} | "
            f"model={case.model_size} | "
            f"device={case.device} | "
            f"compute={case.compute_type} | "
            f"WER={_format_metric(case.wer)} | "
            f"CER={_format_metric(case.cer)} | "
            f"RTF={_format_metric(case.rtf, digits=6)} | "
            f"quality={_format_metric(case.quality_score, digits=0)} | "
            f"retry_gain={_format_metric(case.retry_improvement, digits=2)}"
        )

    gate = report.cpu_fast_path_gate
    if gate:
        print("\nCPU Adaptive Fast Path gate:")
        print(
            f"  ready={str(bool(gate.get('ready'))).lower()} | "
            f"passed={str(bool(gate.get('passed'))).lower()}"
        )
        for pair in gate.get("pairs", []):
            if not isinstance(pair, dict):
                continue
            print(
                "  "
                f"{pair.get('key')} | "
                f"RTF {pair.get('baseline_rtf')} -> {pair.get('candidate_rtf')} | "
                f"reduction={float(pair.get('rtf_reduction', 0.0)) * 100:.1f}% | "
                f"WER delta={_format_metric(pair.get('wer_delta'))} | "
                "reference hallucination delta="
                f"{_format_metric(pair.get('reference_hallucination_delta'))} | "
                f"chunks={pair.get('baseline_chunk_count')} -> "
                f"{pair.get('candidate_chunk_count')} | "
                f"passed={str(bool(pair.get('passed'))).lower()}"
            )
        for issue in gate.get("issues", []):
            print(f"  WARNING: {issue}")


def _print_runtime_payload(payload: dict[str, object]) -> None:
    print("ASR production runtime")
    print(f"Status: {payload.get('status', 'unknown')}")

    checks = payload.get("checks")
    if isinstance(checks, list):
        for raw in checks:
            if not isinstance(raw, dict):
                continue
            status = str(raw.get("status") or "unknown").upper()
            name = str(raw.get("name") or "runtime")
            message = str(raw.get("message") or "")
            print(f"{status:<9} {name:<22} {message}")

    runtime = payload.get("effective_runtime")
    if isinstance(runtime, dict):
        print(
            "Effective runtime: "
            f"model={runtime.get('model')} "
            f"device={runtime.get('device')} "
            f"compute={runtime.get('compute_type')} "
            f"engine={runtime.get('engine')}"
        )

    model = payload.get("model")
    if isinstance(model, dict):
        print(
            "Model lifecycle: "
            f"state={model.get('state')} "
            f"cache_hits={model.get('cache_hits', 0)} "
            f"cache_misses={model.get('cache_misses', 0)}"
        )

    memory = payload.get("memory_capacity")
    if isinstance(memory, dict):
        print(
            "Memory admission: "
            f"available_bytes={memory.get('effective_available_bytes')} "
            f"cgroup={memory.get('cgroup_status')}"
        )

    error = payload.get("error")
    if isinstance(error, dict):
        print(f"ERROR     {error.get('code')} {error.get('message')}", file=sys.stderr)


def _emit_runtime_payload(payload: dict[str, object], *, as_json: bool) -> None:
    from app.core.memory_capacity import probe_memory_capacity

    memory = probe_memory_capacity()
    payload = dict(payload)
    payload["memory_capacity"] = {
        "host_available_bytes": memory.host_available_bytes,
        "cgroup_available_bytes": memory.cgroup_available_bytes,
        "effective_available_bytes": memory.available_bytes,
        "cgroup_status": memory.cgroup_status,
    }
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _print_runtime_payload(payload)


def _run_doctor_command(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    logger = setup_logger(config.log_dir, privacy_mode=config.privacy_mode)
    service = ASRRuntimeService(config, logger=logger)
    report = service.refresh()
    payload: dict[str, object] = service.snapshot()

    if args.audio and not args.deep:
        payload["error"] = {
            "code": "deep_required_for_audio",
            "message": "--audio requires --deep.",
        }
        _emit_runtime_payload(payload, as_json=args.json)
        return 2

    if args.deep:
        try:
            if args.audio:
                if not report.ready:
                    failed = next((check for check in report.checks if check.failed), None)
                    raise RuntimePreparationError(
                        "runtime_preflight_failed" if failed is None else failed.code,
                        "ASR runtime preflight failed." if failed is None else failed.message,
                        exit_code=report.exit_code or 3,
                    )
                input_file = validate_input_file(args.audio)
                result, saved = LocalTranscriber(config, logger).transcribe_file(input_file)
                payload = service.snapshot()
                payload["deep_validation"] = {
                    "status": "passed",
                    "mode": "transcription_smoke",
                    "model": result.model_size,
                    "device": result.device,
                    "detected_language": result.detected_language,
                    "segment_count": len(result.segments),
                    "artifact_kinds": sorted(saved),
                }
            else:
                prepared = service.prepare()
                payload = service.snapshot()
                payload["deep_validation"] = {
                    "status": "passed",
                    "mode": "model_load",
                    **prepared.to_dict(),
                }
        except RuntimePreparationError as exc:
            payload = service.snapshot()
            payload["error"] = {"code": exc.code, "message": str(exc)}
            _emit_runtime_payload(payload, as_json=args.json)
            return exc.exit_code
        except (FileNotFoundError, ValueError) as exc:
            payload["error"] = {
                "code": "invalid_smoke_input",
                "message": str(exc),
            }
            _emit_runtime_payload(payload, as_json=args.json)
            return 2
        except Exception as exc:
            logger.error("Deep transcription smoke failed: %s", type(exc).__name__)
            payload = service.snapshot()
            payload["error"] = {
                "code": "deep_validation_failed",
                "message": "The real ASR transcription smoke failed.",
            }
            _emit_runtime_payload(payload, as_json=args.json)
            return 3

    _emit_runtime_payload(payload, as_json=args.json)
    return int(payload.get("exit_code") or 0)


def _run_prepare_model_command(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    logger = setup_logger(config.log_dir, privacy_mode=config.privacy_mode)
    service = ASRRuntimeService(config, logger=logger)
    try:
        prepared = service.prepare()
    except RuntimePreparationError as exc:
        payload: dict[str, object] = service.snapshot()
        payload["error"] = {"code": exc.code, "message": str(exc)}
        _emit_runtime_payload(payload, as_json=args.json)
        return exc.exit_code

    payload = service.snapshot()
    payload["preparation"] = prepared.to_dict()
    _emit_runtime_payload(payload, as_json=args.json)
    return 0


def _run_benchmark_command(args: argparse.Namespace) -> int:
    config = _config_from_args(args)
    logger = setup_logger(config.log_dir, privacy_mode=config.privacy_mode)

    input_file = validate_input_file(args.input_file)
    reference_path = Path(args.reference).expanduser().resolve() if args.reference else None
    output_path = Path(args.output).expanduser().resolve() if args.output else None

    profiles = tuple(args.profiles) if args.profiles else DEFAULT_BENCHMARK_PROFILES

    matrix = BenchmarkMatrix(
        profiles=profiles,
        compare_prepared_audio=not args.no_compare_prepared_audio,
        compare_retry=not args.no_compare_retry,
        compare_cpu_fast_path=bool(args.compare_cpu_fast_path),
        models=tuple(args.models or ()),
    )

    runner = BenchmarkRunner.from_reference_path(
        config,
        logger,
        reference_path,
    )

    report = runner.run_matrix(input_file, matrix)

    if output_path is not None:
        saved_path = runner.save_report(report, output_path)
    else:
        saved_path = runner.save_next_to_manifest(input_file, report)

    _print_benchmark_summary(report, saved_path)

    return _benchmark_exit_code(
        report,
        require_cpu_fast_path_gate=bool(args.compare_cpu_fast_path),
    )


def _benchmark_exit_code(report, *, require_cpu_fast_path_gate: bool) -> int:
    """Return a process status that cannot hide failed benchmark evidence."""

    if any(case.details.get("error") for case in report.cases):
        return 1
    if not require_cpu_fast_path_gate:
        return 0

    gate = report.cpu_fast_path_gate
    if not gate or not bool(gate.get("ready")):
        return 2
    if not bool(gate.get("passed")):
        return 3
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        return _main(argv)
    except (ResourceUnavailableError, ModelAdmissionError) as exc:
        print(f"Resource refusal: {exc}", file=sys.stderr)
        return 4
    except MediaError as exc:
        print(f"Media preparation error: {exc}", file=sys.stderr)
        return 2


def _main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "evaluate":
        try:
            return run_evaluate_command(args)
        except QualificationPolicyError as exc:
            print(f"Evaluation policy error: {exc}", file=sys.stderr)
            return 2
        except (FileNotFoundError, ValueError) as exc:
            print(f"Evaluation input error: {exc}", file=sys.stderr)
            return 2

    if args.command == "profiles":
        print("Доступные профили:")

        for profile in iter_profile_descriptions():
            print(f"- {profile.name}: {profile.description}")

        return 0

    if args.command == "inspect":
        path = validate_input_file(args.input_file)

        print(json.dumps(inspect_media(path), ensure_ascii=False, indent=2))

        return 0

    if args.command == "clean-cache":
        import shutil

        temp = Path(args.temp_dir)

        if temp.exists():
            shutil.rmtree(temp, ignore_errors=True)

        print(f"Очищено: {temp}")

        return 0

    if args.command == "doctor":
        try:
            return _run_doctor_command(args)
        except (TypeError, ValueError) as exc:
            print(f"Runtime configuration error: {exc}", file=sys.stderr)
            return 2

    if args.command == "prepare-model":
        try:
            return _run_prepare_model_command(args)
        except (TypeError, ValueError) as exc:
            print(f"Runtime configuration error: {exc}", file=sys.stderr)
            return 2

    if args.command == "server":
        config = _config_from_args(args)
        run_server(
            args.host,
            args.port,
            config,
            embedded_worker=not args.no_embedded_worker,
        )

        return 0

    if args.command == "worker":
        config = _config_from_args(args)
        run_local_worker(
            config,
            worker_id=args.worker_id,
            poll_interval_seconds=args.poll_interval,
            stale_job_timeout_seconds=args.stale_timeout_seconds,
            once=args.once,
        )

        return 0

    if args.command == "clean":
        config = _config_from_args(args)
        temp_report = cleanup_old_temp_files(
            max_age_hours=args.temp_hours,
            temp_dir=config.temp_dir,
            job_db_path=config.job_db_path,
        )
        output_report = cleanup_old_outputs(
            max_age_days=args.outputs_days,
            output_dir=config.output_dir,
        )

        print("Cleanup completed.")
        print(f"Temp: scanned={temp_report.scanned}, deleted={temp_report.deleted_items}, bytes={temp_report.deleted_bytes}")
        print(f"Output: scanned={output_report.scanned}, deleted={output_report.deleted_items}, bytes={output_report.deleted_bytes}")

        if temp_report.skipped or output_report.skipped:
            print("Skipped:")
            for item in [*temp_report.skipped, *output_report.skipped][:20]:
                print(f"  - {item}")

        if temp_report.errors or output_report.errors:
            print("Errors:")
            for item in [*temp_report.errors, *output_report.errors][:20]:
                print(f"  - {item}")

        return 0

    if args.command == "benchmark":
        return _run_benchmark_command(args)

    config = _config_from_args(args)
    logger = setup_logger(config.log_dir, privacy_mode=config.privacy_mode)

    if args.command == "transcribe":
        input_file = validate_input_file(args.input_file)
        transcriber = LocalTranscriber(config, logger)
        result, saved = transcriber.transcribe_file(input_file)

        print("\nГотово.")
        print(f"Файл: {input_file.name if config.privacy_mode else input_file}")
        print(f"Профиль: {result.profile_name}")
        print(f"Модель: {result.model_size}")
        print(f"Устройство: {result.device}")
        print(f"Сегментов: {len(result.segments)}")
        print(f"Язык: {result.detected_language}")

        if result.pipeline_telemetry is not None:
            telemetry = result.pipeline_telemetry
            print(f"RTF: {telemetry.rtf:.6f}")
            print(f"Processing time: {telemetry.processing_seconds:.2f}s")
            print(f"ASR inference: {telemetry.asr_inference_seconds_total:.2f}s")

        _print_saved(saved)

        return 0

    if args.command == "batch":
        input_dir = Path(args.input_dir).expanduser().resolve()

        if not input_dir.exists() or not input_dir.is_dir():
            raise FileNotFoundError(f"Папка не найдена: {input_dir}")

        files = iter_media_files(input_dir, recursive=args.recursive)

        if not files:
            print("Медиафайлы не найдены.")
            return 0

        print(f"Найдено файлов: {len(files)}")

        for index, file in enumerate(files, start=1):
            print(f"\n[{index}/{len(files)}] {file.name}")

            transcriber = LocalTranscriber(config, logger)
            result, saved = transcriber.transcribe_file(file)

            print(f"Профиль: {result.profile_name}")
            print(f"Модель: {result.model_size}")
            print(f"Устройство: {result.device}")
            print(f"Сегментов: {len(result.segments)}")

            if result.pipeline_telemetry is not None:
                telemetry = result.pipeline_telemetry
                print(f"RTF: {telemetry.rtf:.6f}")
                print(f"Processing time: {telemetry.processing_seconds:.2f}s")

            _print_saved(saved)

        return 0

    parser.error("Unknown command")

    return 2
