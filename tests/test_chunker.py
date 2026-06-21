from app.media.chunker import build_chunk_plan


def test_single_chunk():
    chunks = build_chunk_plan(10, 30, 2)
    assert len(chunks) == 1
    assert chunks[0].start == 0


def test_multiple_chunks_overlap():
    chunks = build_chunk_plan(100, 30, 5)
    assert chunks[1].start == 25
    assert chunks[1].drop_overlap_before == 5
