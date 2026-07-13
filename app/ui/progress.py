from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

AdvanceCallback = Callable[[int], None]


def _noop_advance(step: int = 1) -> None:
    del step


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
    def task(
        self,
        description: str,
        total: int | None = None,
    ) -> Iterator[AdvanceCallback]:
        if not self.enabled:
            yield _noop_advance
            return

        try:
            from rich.progress import (
                BarColumn,
                Progress,
                SpinnerColumn,
                TextColumn,
                TimeElapsedColumn,
            )

            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("{task.completed}/{task.total}" if total is not None else ""),
                TimeElapsedColumn(),
            ) as progress:
                task_id = progress.add_task(
                    description,
                    total=total,
                )

                def advance(step: int = 1) -> None:
                    progress.advance(task_id, step)

                yield advance

        except Exception:
            print(description)
            yield _noop_advance
