"""Unit tests for Smart Meeting Minutes pipeline."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import MeetingMinutesPipeline  # noqa: E402


def test_process_audio_normal(tmp_path: Path) -> None:
    """Valid WAV audio returns speaker turns with transcribed text."""
    wav_path = tmp_path / "meeting.wav"
    sf.write(str(wav_path), np.zeros(16000, dtype=np.float32), 16000)

    mock_diar = MagicMock(return_value=[np.ones(8000, dtype=np.float32), np.ones(8000, dtype=np.float32)])
    mock_asr = MagicMock(side_effect=[[("hello everyone",)], [("let us start",)]])

    with patch("pipeline.DiarizeSpeech.from_pretrained", return_value=mock_diar), patch(
        "pipeline.Speech2Text.from_pretrained", return_value=mock_asr
    ):
        pipe = MeetingMinutesPipeline(diar_model_tag="dummy/diar", asr_model_tag="dummy/asr")
        turns = pipe.process_audio(wav_path)

    assert len(turns) == 2
    assert turns[0].speaker == "Speaker 1"
    assert turns[0].text == "hello everyone"
    assert turns[1].speaker == "Speaker 2"
    assert turns[1].text == "let us start"


def test_process_audio_missing_file() -> None:
    """Missing audio file raises FileNotFoundError."""
    with patch("pipeline.DiarizeSpeech.from_pretrained", return_value=MagicMock()), patch(
        "pipeline.Speech2Text.from_pretrained", return_value=MagicMock()
    ):
        pipe = MeetingMinutesPipeline(diar_model_tag="dummy/diar", asr_model_tag="dummy/asr")
        with pytest.raises(FileNotFoundError, match="Audio file not found"):
            pipe.process_audio("nonexistent_meeting.wav")
