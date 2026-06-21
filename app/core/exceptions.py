class TranscriberError(RuntimeError):
    """Base application error."""


class MediaError(TranscriberError):
    """Raised when FFmpeg/FFprobe/media processing fails."""


class ASRError(TranscriberError):
    """Raised when speech recognition fails."""


class OptionalFeatureError(TranscriberError):
    """Raised when an optional feature is requested but dependency/config is missing."""
