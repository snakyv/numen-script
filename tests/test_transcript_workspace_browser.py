from __future__ import annotations

import os
import socket
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Thread

import pytest
import uvicorn

from app.api.server import create_app
from app.core.config import AppConfig
from app.storage.artifact_store import ArtifactStore
from app.storage.repository import SQLiteJobRepository, WebJob, utc_now

playwright_api = pytest.importorskip("playwright.sync_api")


def _config(tmp_path: Path) -> AppConfig:
    return replace(
        AppConfig.from_env(),
        output_dir=tmp_path / "output",
        log_dir=tmp_path / "logs",
        temp_dir=tmp_path / "temp",
        job_db_path=tmp_path / "db" / "jobs.sqlite3",
        job_gc_enabled=False,
        asr_preflight_enabled=False,
    )


def _seed_database(config: AppConfig, tmp_path: Path) -> str:
    repository = SQLiteJobRepository(config.job_db_path)
    artifact_store = ArtifactStore.from_database_path(config.job_db_path)
    try:
        job_id = "browser-workspace-job"
        upload = tmp_path / "meeting.wav"
        upload.write_bytes(b"audio")
        now = utc_now()
        repository.create(
            WebJob(
                id=job_id,
                status="completed",
                original_filename=upload.name,
                uploaded_path=str(upload),
                created_at=now,
                updated_at=now,
                progress_message="Completed",
            )
        )
        result = {
            "segments": [
                {
                    "id": 1,
                    "start": 0.0,
                    "end": 1.2,
                    "text": "Original first segment",
                    "speaker": "SPEAKER_00",
                },
                {
                    "id": 2,
                    "start": 1.2,
                    "end": 2.4,
                    "text": "Original second segment",
                    "speaker": "SPEAKER_01",
                },
            ],
            "detected_language": "en",
            "duration_seconds": 2.4,
            "profile_name": "balanced",
            "settings": {},
        }
        metadata, files = artifact_store.publish_transcription(
            job_id,
            result_payload=result,
            exported_files={},
        )
        assert repository.update(job_id, result=metadata, files=files) is not None
        return job_id
    finally:
        repository.close()


@contextmanager
def _serve(app):
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(128)
    port = listener.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="error",
            access_log=False,
            ws="none",
        )
    )
    thread = Thread(
        target=server.run,
        kwargs={"sockets": [listener]},
        daemon=True,
    )
    thread.start()
    deadline = time.monotonic() + 10.0
    while not server.started and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.02)
    if not server.started:
        server.should_exit = True
        thread.join(timeout=5.0)
        listener.close()
        raise RuntimeError("Test server did not start.")
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10.0)
        listener.close()
        if thread.is_alive():
            raise RuntimeError("Test server did not stop.")


def _browser_launch_options(playwright) -> dict[str, object]:
    explicit = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE", "").strip()
    if explicit:
        if not Path(explicit).is_file():
            pytest.skip(f"Configured Chromium executable does not exist: {explicit}")
        return {"headless": True, "executable_path": explicit}

    if not Path(playwright.chromium.executable_path).is_file():
        pytest.skip("Chromium is not installed; run: python -m playwright install chromium")
    return {"headless": True}


def _wait_until_saved(page) -> None:
    page.locator("#editorSaveStatus[data-state='saved']").wait_for(timeout=15_000)


def _replace_contenteditable(locator, text: str) -> None:
    locator.click()
    locator.press("Control+A")
    locator.press_sequentially(text)


def test_real_browser_autosave_outbox_conflict_history_and_export(tmp_path: Path) -> None:
    config = _config(tmp_path)
    job_id = _seed_database(config, tmp_path)
    app = create_app(config)

    with _serve(app) as base_url, playwright_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch(**_browser_launch_options(playwright))
        context = browser.new_context(accept_downloads=True)
        first_page = context.new_page()
        page_errors: list[str] = []
        first_page.on("pageerror", lambda error: page_errors.append(str(error)))
        editor_url = f"{base_url}/editor/{job_id}"

        first_page.goto(editor_url, wait_until="networkidle")
        _wait_until_saved(first_page)
        first_text = first_page.locator("[data-role='segment-text']").first
        _replace_contenteditable(first_text, "Alpha Beta")

        first_page.locator("[data-role='speaker']").first.click()
        first_page.locator("#speakerNameInput").fill("Alice")
        first_page.locator("#applySpeakerNameAll").click()

        first_text.evaluate(
            """element => {
                element.focus();
                const selection = window.getSelection();
                const range = document.createRange();
                range.setStart(element.firstChild, 5);
                range.collapse(true);
                selection.removeAllRanges();
                selection.addRange(range);
            }"""
        )
        first_page.keyboard.press("Enter")
        assert first_page.locator(".segment-card").count() == 3
        split_text = first_page.locator("[data-role='segment-text']").nth(1)
        split_text.click()
        first_page.keyboard.press("Home")
        first_page.keyboard.press("Backspace")
        assert first_page.locator(".segment-card").count() == 2

        first_page.locator("#saveTranscriptNow").click()
        _wait_until_saved(first_page)
        first_page.reload(wait_until="networkidle")
        assert first_page.locator("[data-role='segment-text']").first.inner_text() == "Alpha Beta"
        assert first_page.locator("[data-role='speaker']").first.text_content().strip() == "Alice"

        def fail_transcript_writes(route) -> None:
            if route.request.method == "PUT":
                route.abort("internetdisconnected")
            else:
                route.continue_()

        first_page.route("**/api/jobs/*/transcript", fail_transcript_writes)
        _replace_contenteditable(
            first_page.locator("[data-role='segment-text']").first,
            "Offline durable edit",
        )
        first_page.locator("#saveTranscriptNow").click()
        first_page.locator("#editorSaveStatus[data-state='offline']").wait_for(timeout=10_000)
        first_page.reload(wait_until="domcontentloaded")
        first_page.wait_for_function(
            """expected => document.querySelector("[data-role='segment-text']")?.textContent.trim() === expected""",
            arg="Offline durable edit",
            timeout=10_000,
        )
        assert (
            first_page.locator("[data-role='segment-text']").first.text_content().strip()
            == "Offline durable edit"
        )
        first_page.unroute("**/api/jobs/*/transcript", fail_transcript_writes)
        first_page.locator("#saveTranscriptNow").click()
        _wait_until_saved(first_page)

        second_page = context.new_page()
        second_page.on("pageerror", lambda error: page_errors.append(str(error)))
        second_page.goto(editor_url, wait_until="networkidle")
        _wait_until_saved(second_page)
        _replace_contenteditable(
            first_page.locator("[data-role='segment-text']").first,
            "First tab wins",
        )
        first_page.locator("#saveTranscriptNow").click()
        _wait_until_saved(first_page)

        _replace_contenteditable(
            second_page.locator("[data-role='segment-text']").first,
            "Stale second tab",
        )
        second_page.locator("#saveTranscriptNow").click()
        conflict = second_page.get_by_role("dialog", name="Resolve transcript conflict")
        conflict.wait_for(timeout=10_000)
        conflict.get_by_role("button", name="Use server version").click()
        second_page.wait_for_function(
            """expected => document.querySelector("[data-role='segment-text']")?.textContent.trim() === expected""",
            arg="First tab wins",
            timeout=10_000,
        )
        _wait_until_saved(second_page)
        assert (
            second_page.locator("[data-role='segment-text']").first.text_content().strip() == "First tab wins"
        )

        first_page.locator("#transcriptVersionHistory").click()
        history = first_page.get_by_role("dialog", name="Transcript version history")
        history.wait_for(timeout=10_000)
        revision_one = history.locator(".transcript-version-row").filter(has_text="Revision 1")
        first_page.once("dialog", lambda dialog: dialog.accept())
        revision_one.get_by_role("button", name="Restore").click()
        first_page.wait_for_function(
            """expected => document.querySelector("[data-role='segment-text']")?.textContent.trim() === expected""",
            arg="Original first segment",
            timeout=10_000,
        )
        _wait_until_saved(first_page)
        assert (
            first_page.locator("[data-role='segment-text']").first.text_content().strip()
            == "Original first segment"
        )

        first_page.locator("#downloadEdited").click()
        export_dialog = first_page.get_by_role("dialog", name="Export edited transcript")
        with first_page.expect_download(timeout=10_000) as download_info:
            export_dialog.get_by_role("button", name="Export").click()
        download = download_info.value
        exported_text = Path(download.path()).read_text(encoding="utf-8")
        assert "Original first segment" in exported_text
        assert not page_errors

        context.close()
        browser.close()
