from app.core.models import TranscriptSegment
from app.postprocess.quality_checker import add_quality_flags


def test_low_confidence_flag():
    seg = TranscriptSegment(id=1, start=0, end=1, text="hello", avg_logprob=-2.0)
    add_quality_flags([seg])
    assert "low_confidence" in seg.quality_flags
