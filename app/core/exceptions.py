class TranscriberError(RuntimeError):
    """Base application error."""


class MediaError(TranscriberError):
    """Raised when FFmpeg/FFprobe/media processing fails."""


class MediaDependencyError(MediaError):
    """Raised when a required external media executable is unavailable."""


class ASRError(TranscriberError):
    """Raised when speech recognition fails."""


class OptionalFeatureError(TranscriberError):
    """Raised when an optional feature is requested but dependency/config is missing."""
