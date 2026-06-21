from app.benchmark.metrics import cer, wer


def test_wer_exact_match():
    assert wer("hello world", "hello world") == 0


def test_wer_one_substitution():
    assert wer("hello world", "hello there") == 0.5


def test_cer_exact_match():
    assert cer("abc", "abc") == 0
