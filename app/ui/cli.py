from __future__ import annotations

import argparse
from pathlib import Path

from app.api.server import run_server
from app.benchmark.runner import run_benchmark
from app.core.config import AppConfig, ENGINE_NAMES, PROFILE_NAMES, iter_profile_descriptions
from app.core.pipeline import LocalTranscriber
from app.media.file_utils import iter_media_files, validate_input_file
from app.media.probe import inspect_media
from app.ui.logger import setup_logger


def str_to_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("Ожидается true/false.")


def add_common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--profile", choices=PROFILE_NAMES)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir")
    parser.add_argument("--log-dir")
    parser.add_argument("--temp-dir")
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
    parser.add_argument("--sample-rate", type=int)
    parser.add_argument("--audio-enhance", action="store_true")
    parser.add_argument("--normalize-audio", action="store_true")
    parser.add_argument("--remove-silence", action="store_true")
    parser.add_argument("--privacy-mode", action="store_true")
    parser.add_argument("--vocabulary-files", nargs="*", default=None)
    parser.add_argument("--correction-dict")
    parser.add_argument("--diarize", action="store_true")
    parser.add_argument("--min-speakers", type=int)
    parser.add_argument("--max-speakers", type=int)
    parser.add_argument("--align-words", action="store_true")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--chapters", action="store_true")
    parser.add_argument("--action-items", action="store_true")
    parser.add_argument("--keywords", action="store_true")
    parser.add_argument("--hf-token")
    parser.add_argument("--smart-audio-prep", type=str_to_bool, nargs="?", const=True)
    parser.add_argument("--create-browser-preview", type=str_to_bool, nargs="?", const=True)
    parser.add_argument("--confidence-retry", type=str_to_bool, nargs="?", const=True)
    parser.add_argument("--confidence-retry-max-segments", type=int)
    parser.add_argument("--confidence-retry-padding-seconds", type=float)
    parser.add_argument("--confidence-retry-min-improvement", type=int)
    parser.add_argument("--confidence-retry-beam-size", type=int)
    for export in ["txt", "txt-timestamps", "srt", "vtt", "ass", "csv", "json", "markdown", "html", "lrc", "docx"]:
        dest = "export_" + export.replace("-", "_")
        parser.add_argument(f"--export-{export}", dest=dest, type=str_to_bool, nargs="?", const=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Transcriber Pro — локальная профессиональная транскрибация.")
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

    benchmark = sub.add_parser("benchmark", help="Запустить WER/CER/RTF benchmark")
    benchmark.add_argument("samples_dir")
    benchmark.add_argument("--references", required=True)
    benchmark.add_argument("--output", default="benchmarks/results/benchmark.csv")
    add_common_options(benchmark)

    server = sub.add_parser("server", help="Запустить FastAPI server")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=8000)
    add_common_options(server)

    clean = sub.add_parser("clean-cache", help="Очистить временную папку")
    clean.add_argument("--temp-dir", default=".temp")
    return parser


def _config_from_args(args: argparse.Namespace) -> AppConfig:
    config = AppConfig.from_env().merged_with_namespace(args)
    config.validate()
    return config


def _print_saved(saved: dict[str, Path]) -> None:
    print("\nСохранено:")
    for kind, path in saved.items():
        print(f"  {kind}: {path}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "profiles":
        print("Доступные профили:")
        for profile in iter_profile_descriptions():
            print(f"- {profile.name}: {profile.description}")
        return 0

    if args.command == "inspect":
        path = validate_input_file(args.input_file)
        import json

        print(json.dumps(inspect_media(path), ensure_ascii=False, indent=2))
        return 0

    if args.command == "clean-cache":
        import shutil

        temp = Path(args.temp_dir)
        if temp.exists():
            shutil.rmtree(temp, ignore_errors=True)
        print(f"Очищено: {temp}")
        return 0

    if args.command == "server":
        config = _config_from_args(args)
        run_server(args.host, args.port, config)
        return 0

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
            _result, saved = transcriber.transcribe_file(file)
            _print_saved(saved)
        return 0

    if args.command == "benchmark":
        output = run_benchmark(Path(args.samples_dir), Path(args.references), config, Path(args.output))
        print(f"Benchmark сохранён: {output}")
        return 0

    parser.error("Unknown command")
    return 2
