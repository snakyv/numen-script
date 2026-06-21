from __future__ import annotations


def format_timestamp(seconds: float, *, always_include_hours: bool = True, decimal_marker: str = ".") -> str:
    seconds = max(0.0, seconds)
    milliseconds = round(seconds * 1000)
    hours = milliseconds // 3_600_000
    milliseconds -= hours * 3_600_000
    minutes = milliseconds // 60_000
    milliseconds -= minutes * 60_000
    secs = milliseconds // 1000
    milliseconds -= secs * 1000
    if always_include_hours or hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}{decimal_marker}{milliseconds:03d}"
    return f"{minutes:02d}:{secs:02d}{decimal_marker}{milliseconds:03d}"


def format_ass_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    centiseconds = round(seconds * 100)
    hours = centiseconds // 360000
    centiseconds -= hours * 360000
    minutes = centiseconds // 6000
    centiseconds -= minutes * 6000
    secs = centiseconds // 100
    centiseconds -= secs * 100
    return f"{hours}:{minutes:02d}:{secs:02d}.{centiseconds:02d}"
