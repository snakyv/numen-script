# Transcriber Pro

Профессиональный локальный транскрибатор аудио и видео для PyCharm / Python 3.12.

Проект сделан как улучшенная версия исходного CLI-транскрибатора: код разделён на модули, добавлены профили скорости/качества, пакетная обработка, расширенный экспорт, контроль качества, словари исправлений, privacy mode, benchmark-метрики, FastAPI-сервер и заготовки для diarization / WhisperX alignment.

## Что умеет

- локальная транскрибация аудио и видео через `faster-whisper`;
- автоматический выбор CPU/CUDA через CTranslate2;
- профили `draft`, `balanced`, `balanced_batch`, `long_cpu`, `max_quality`;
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
python main.py transcribe lecture.mp4 --vocabulary vocabulary/project_terms.txt --correction-dict corrections/ru.json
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

Benchmark:

```bash
python main.py benchmark benchmarks/samples --references benchmarks/references
```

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
