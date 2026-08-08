# Transcriber Pro

Профессиональный локальный транскрибатор аудио и видео для PyCharm / Python 3.12.

Проект сделан как улучшенная версия исходного CLI-транскрибатора: код разделён на модули, добавлены профили скорости/качества, пакетная обработка, расширенный экспорт, контроль качества, словари исправлений, privacy mode, benchmark-метрики, FastAPI-сервер и заготовки для diarization / WhisperX alignment.

## Что умеет

- локальная транскрибация аудио и видео через `faster-whisper`;
- автоматический выбор CPU/CUDA через CTranslate2;
- профили `draft`, `balanced`, `balanced_batch`, `long_cpu`, `realtime_quality`, `max_quality`;
- обработка длинных файлов чанками;
- resume через manifest/checkpoints;
- VAD-настройки;
- audio enhancement через FFmpeg-фильтры;
- словарь терминов и автозамены;
- поиск подозрительных сегментов: low confidence, hallucination risk, repetition;
- экспорт: TXT, timestamps TXT, SRT, VTT, ASS, CSV, JSON, Markdown, HTML editor, LRC, DOCX;
- batch mode для папки файлов;
- benchmark: WER, CER, RTF;
- FastAPI server с OpenAI-compatible endpoint `/v1/audio/transcriptions`;
- optional diarization через `pyannote.audio`;
- optional alignment через `whisperx`.

## Установка в PyCharm

1. Открой папку проекта в PyCharm.
2. Создай виртуальное окружение Python 3.12.
3. Установи зависимости:

```bash
pip install -r requirements.txt
```

Для разработки и тестов:

```bash
pip install -r requirements-dev.txt
```

Для diarization / alignment установи optional-зависимости вручную:

```bash
pip install pyannote.audio whisperx
```

Также должен быть установлен FFmpeg, чтобы команды `ffmpeg` и `ffprobe` были доступны из терминала.

## Быстрый запуск

```bash
python main.py transcribe "C:\path\to\file.mp4"
```

Старый стиль тоже поддерживается:

```bash
python main.py "C:\path\to\file.mp4"
```

## Примеры

Черновик быстро:

```bash
python main.py transcribe file.mp4 --profile draft
```

Максимальное качество:

```bash
python main.py transcribe file.mp4 --profile max_quality
```

Пакетная обработка папки:

```bash
python main.py batch input_folder --profile balanced --recursive
```

Словарь терминов и исправления:

```bash
python main.py transcribe lecture.mp4 --vocabulary-files vocabulary/project_terms.txt --correction-dict corrections/ru.json
```

Privacy mode:

```bash
python main.py transcribe private.mp4 --privacy-mode
```

Diarization, если установлен `pyannote.audio` и задан токен:

```bash
python main.py transcribe meeting.mp4 --diarize --min-speakers 2 --max-speakers 4
```

Server:

```bash
python main.py server --host 127.0.0.1 --port 8000
```

## Изоляция ML-процесса воркера

Embedded worker сервера и команда `python main.py worker` по умолчанию запускают
блокирующий ML-пайплайн в отдельном процессе, созданном через `spawn`. Основной
процесс продолжает обновлять lease/heartbeat, обрабатывать отмену и единолично
публиковать результат в SQLite. Успешные задания переиспользуют тёплый дочерний
процесс и кэш модели; после ошибки, отмены или зависания процесс уничтожается.

При штатной остановке незавершённый run сначала физически останавливается, затем
атомарно помечается `worker_shutdown` и, если разрешено, ставится в очередь на
восстановление из проверенных checkpoints. Настройки границы находятся в
`.env.example` (`WORKER_PROCESS_*`, `WORKER_CANCEL_*`, `WORKER_TERMINATE_*`,
`WORKER_SHUTDOWN_*`). Значение `WORKER_PROCESS_ISOLATION=false` рекомендуется
только для диагностики: inline-режим невозможно принудительно прервать внутри
зависшего native-вызова.

Benchmark одного файла:

```bash
python main.py benchmark sample.wav --reference reference.txt
```

## Quality Lab и публичный smoke benchmark

Подготовленный `test-clean.tar.gz` импортируется безопасной PowerShell-командой:

```powershell
.\scripts\prepare_benchmark_data.ps1 `
  -TestCleanArchive "C:\Users\v0303\Downloads\test-clean.tar.gz" `
  -ClipsPerSplit 12 `
  -Offline
```

Импорт создаёт локальный draft-корпус из 36 файлов: по 12 записей в
`calibration`, `validation` и `test`. Draft и scaffolded предупреждения ожидаемы:
автоматический импорт никогда не подменяет независимую human review.

Посмотреть доступные qualification policies:

```powershell
python main.py evaluate policies
```

Рекомендуемый первый запуск выполняется одной командой:

```powershell
.\scripts\run_public_benchmark_smoke.ps1
```

CPU-only вариант:

```powershell
.\scripts\run_public_benchmark_smoke.ps1 `
  -Device cpu `
  -ComputeType int8
```

Эквивалентный ручной запуск:

```powershell
python main.py evaluate run `
  benchmarks/corpus.public-smoke.local.json `
  --run-id public-seed-validation-01 `
  --output-root benchmarks/runs `
  --policy core_text `
  --profile draft `
  --split validation `
  --fail-fast
```

`core_text` измеряет WER, CER и RTF, но не может дать release verdict. Политика
`full_release` предназначена только для frozen-корпуса с независимо проверенными
аннотациями и полным coverage. Не используйте `--release` для публичного smoke seed.

## Product Challenge Qualification v1

PCQ-v1 — отдельный fail-closed протокол для frozen RU/UK/EN/ES/PL корпуса. Перед
запуском он проверяет Python, FFmpeg/FFprobe, MeetEval, pyannote, HF token,
неизменность policy/governance-файлов, clean Git и закреплённую ревизию модели:

```powershell
python main.py evaluate doctor `
  --corpus benchmarks/corpus_v2.json `
  --policy product_challenge_v1 `
  --hardware-label "rtx4090-win11-cuda12" `
  --development
```

Development-режим показывает незакрытые release-требования предупреждениями. Сам
воспроизводимый protocol выполняется только после human review/freeze и clean commit:

```powershell
$env:HF_TOKEN = "hf_..."
.\scripts\run_product_challenge_v1.ps1 `
  -Corpus "benchmarks/corpus_v2.json" `
  -HardwareLabel "rtx4090-win11-cuda12" `
  -ModelRevision "<40-character-hugging-face-commit>" `
  -UseWsl
```

Сценарий делает один process-cold run, минимум три warm run с одинаковым seed,
проверяет integrity каждого результата и строит stability-отчёт с median/p95. Для
регрессионного verdict передаются также `-BaselineRun` и `-BaselineStability`;
ускорение по одному случайному запуску не принимается. MeetEval 0.4.3 запускается
в подготовленном WSL2/Linux окружении через `-UseWsl`; подготовка окружения:
`scripts/setup_pcq_wsl.ps1`.

Точные команды и ожидаемые результаты: `benchmarks/PCQ_V1_TESTING.md`.

Подробности находятся в `benchmarks/README.md`, `benchmarks/DATASET_CARD.md` и
`benchmarks/ANNOTATION_GUIDE.md`.

## Результаты

Файлы сохраняются в:

```text
output/<имя_файла>_<hash>/
```

Это защищает от конфликта, если два файла называются одинаково.

## Важные файлы

- `.env.example` — пример настроек, настоящий `.env` не коммитить.
- `app/core/config.py` — профили и конфигурация.
- `app/core/pipeline.py` — главный pipeline.
- `app/asr/faster_whisper_engine.py` — ASR-движок.
- `app/export/` — экспортеры.
- `app/postprocess/` — исправления, нормализация, quality flags.
- `app/api/server.py` — FastAPI.
- `tests/` — базовые тесты.

## Ограничения

Некоторые профессиональные функции требуют optional-зависимостей и моделей:

- diarization требует `pyannote.audio` и Hugging Face token;
- WhisperX alignment требует `whisperx`;
- DOCX export требует `python-docx`;
- FastAPI server требует `fastapi` и `uvicorn`.

Если optional-библиотека не установлена, проект не падает при импорте, а сообщает понятную ошибку при попытке использовать конкретную функцию.
