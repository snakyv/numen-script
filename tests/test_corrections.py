from app.postprocess.corrections import CorrectionDictionary


def test_correction_dictionary():
    d = CorrectionDictionary({"фастер виспер": "faster-whisper"})
    assert d.apply("это фастер виспер") == "это faster-whisper"
