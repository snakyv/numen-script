from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator


class ProgressReporter:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._rich_progress = None

    def info(self, message: str) -> None:
        if not self.enabled:
            return
        try:
            from rich.console import Console

            Console().print(message)
        except Exception:
            print(message)

    @contextmanager
    def task(self, description: str, total: int | None = None) -> Iterator[callable]:
        if not self.enabled:
            yield lambda advance=1: None
            return
        try:
            from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("{task.completed}/{task.total}" if total else ""),
                TimeElapsedColumn(),
            ) as progress:
                task_id = progress.add_task(description, total=total)

                def advance(step: int = 1) -> None:
                    progress.advance(task_id, step)

                yield advance
        except Exception:
            print(description)
            yield lambda advance=1: None
