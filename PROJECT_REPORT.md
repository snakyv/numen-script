# Отчёт об улучшении проекта

## Главные изменения

1. Проект разделён на профессиональные модули: `core`, `media`, `asr`, `vad`, `diarization`, `alignment`, `postprocess`, `export`, `storage`, `api`, `ui`.
2. Старый монолитный подход заменён на pipeline `LocalTranscriber`, который координирует этапы, но не хранит всю логику в одном файле.
3. Добавлен CLI с подкомандами: `transcribe`, `batch`, `profiles`, `inspect`, `benchmark`, `server`, `clean-cache`.
4. Добавлены профили качества/скорости: `draft`, `balanced`, `balanced_batch`, `long_cpu`, `max_quality`.
5. Результаты сохраняются в `output/<stem>_<hash>/`, чтобы не было конфликтов одинаковых имён файлов.
6. `.env` заменён на безопасный `.env.example`, настоящий `.env` добавлен в `.gitignore`.
7. Добавлены расширенные экспорты: TXT, TXT timestamps, SRT, VTT, ASS, CSV, JSON, Markdown, HTML editor, LRC, DOCX.
8. Добавлен модуль quality checker: low confidence, hallucination risk, high compression ratio, repetition risk.
9. Добавлены словари терминов и correction dictionary.
10. Добавлены benchmark-метрики WER, CER, RTF.
11. Добавлен FastAPI server и OpenAI-compatible endpoint.
12. Добавлены optional-интеграции для diarization через pyannote и alignment через WhisperX.
13. Добавлен privacy mode.
14. Добавлены базовые тесты.

## Что можно запускать сразу

```bash
python main.py profiles
python main.py transcribe file.mp4 --profile draft
python main.py batch input_folder --recursive
python main.py inspect file.mp4
python main.py benchmark benchmarks/samples --references benchmarks/references
python main.py server --host 127.0.0.1 --port 8000
pytest
```

## Что требует внешних программ / моделей

- FFmpeg нужен для любого реального аудио/видео.
- faster-whisper скачивает модель при первом запуске.
- CUDA работает только при корректной установке CUDA/cuDNN и поддержке CTranslate2.
- Diarization требует `pyannote.audio` и `HF_TOKEN`.
- WhisperX alignment требует установленный `whisperx` и адаптацию под конкретную версию API.

## Проверки, выполненные при сборке

- `python -m compileall -q .` — успешно.
- `python main.py profiles` — успешно.
- `python -m pytest -q` — 7 tests passed.
