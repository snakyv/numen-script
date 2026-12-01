from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from app.core.exceptions import MediaError
from app.core.resource_contract import ResourceUnavailableError
from app.ml.residency import ModelAdmissionError
from app.ui import cli


@pytest.mark.parametrize("error,exit_code,label", [
    (ModelAdmissionError("required=2458 MB, available=2432 MB"), 4, "Resource refusal"),
    (ResourceUnavailableError("preparation: insufficient disk"), 4, "Resource refusal"),
    (MediaError("required PCM16 conversion failed"), 2, "Media preparation error"),
])
def test_expected_refusals_keep_nonzero_exit_without_traceback(tmp_path, monkeypatch, capsys, error, exit_code, label):
    source = tmp_path / "sample.wav"
    source.write_bytes(b"fixture")
    monkeypatch.setattr(cli, "_config_from_args", lambda _args: SimpleNamespace(log_dir=tmp_path, privacy_mode=False))
    monkeypatch.setattr(cli, "setup_logger", lambda *_a, **_k: logging.getLogger("test.cli.refusal"))
    class RefusedTranscriber:
        def __init__(self, *_args):
            pass
        def transcribe_file(self, _path):
            raise error
    monkeypatch.setattr(cli, "LocalTranscriber", RefusedTranscriber)
    assert cli.main(["transcribe", str(source)]) == exit_code
    output = capsys.readouterr()
    assert label in output.err
    assert str(error) in output.err
    assert "Traceback" not in output.err
    assert "Готово" not in output.out


def test_unexpected_programming_error_is_not_silently_classified_as_resource_denial(monkeypatch):
    def fail(_args):
        raise RuntimeError("unexpected defect")
    monkeypatch.setattr(cli, "_main", fail)
    with pytest.raises(RuntimeError, match="unexpected defect"):
        cli.main([])
