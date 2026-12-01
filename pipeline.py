"""Smart Meeting Minutes Generator pipeline (Speaker Diarization + ASR)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import soundfile as sf

from espnet2.bin.asr_inference import Speech2Text
from espnet2.bin.diar_inference import DiarizeSpeech


@dataclass
class SpeakerTurn:
    """Represents a single speaker segment and its transcribed text."""

    speaker: str
    start_sec: float
    end_sec: float
    text: str


class MeetingMinutesPipeline:
    """Chains ESPnet Diarization and ASR to produce speaker-attributed minutes."""

    def __init__(
        self,
        diar_model_tag: Optional[str] = None,
        asr_model_tag: Optional[str] = None,
        diar_train_config: Optional[str] = None,
        diar_model_file: Optional[str] = None,
        asr_train_config: Optional[str] = None,
        asr_model_file: Optional[str] = None,
        device: str = "cpu",
        num_spk: int = 2,
    ) -> None:
        if diar_model_tag:
            self.diarizer = DiarizeSpeech.from_pretrained(
                diar_model_tag, device=device, num_spk=num_spk
            )
        elif diar_train_config and diar_model_file:
            self.diarizer = DiarizeSpeech(
                train_config=diar_train_config,
                model_file=diar_model_file,
                device=device,
                num_spk=num_spk,
            )
        else:
            raise ValueError(
                "Provide either diar_model_tag or both diar_train_config and diar_model_file."
            )

        if asr_model_tag:
            self.asr = Speech2Text.from_pretrained(asr_model_tag, device=device)
        elif asr_train_config and asr_model_file:
            self.asr = Speech2Text(
                asr_train_config=asr_train_config,
                asr_model_file=asr_model_file,
                device=device,
            )
        else:
            raise ValueError(
                "Provide either asr_model_tag or both asr_train_config and asr_model_file."
            )

    def process_audio(self, audio_path: str | Path) -> List[SpeakerTurn]:
        """Run diarization then ASR on each detected speaker segment."""
        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")

        speech, sample_rate = sf.read(str(path), dtype="float32")
        if speech.ndim > 1:
            speech = np.mean(speech, axis=1)
        if speech.size == 0:
            raise ValueError(f"Audio file is empty: {path}")

        # 1. Diarize audio into per-speaker activity masks/tracks
        diar_input = speech[None, :] if isinstance(self.diarizer, DiarizeSpeech) else speech
        diar_outputs = self.diarizer(diar_input)
        turns: List[SpeakerTurn] = []

        # Case A: ESPnet DiarizeSpeech returns (None, spk_prediction) of shape (batch, frames, num_spk)
        if (
            isinstance(diar_outputs, tuple)
            and len(diar_outputs) == 2
            and diar_outputs[0] is None
            and diar_outputs[1] is not None
        ):
            activity = np.asarray(diar_outputs[1], dtype=np.float32)
            if activity.ndim == 3:
                activity = activity[0]
            num_frames, num_spk = activity.shape
            if num_frames > 0 and num_spk > 0:
                samples_per_frame = len(speech) / float(num_frames)
                for spk_idx in range(num_spk):
                    active = activity[:, spk_idx] >= 0.5
                    # Find contiguous active intervals
                    padded = np.concatenate(([False], active, [False]))
                    starts = np.where(~padded[:-1] & padded[1:])[0]
                    ends = np.where(padded[:-1] & ~padded[1:])[0]
                    for start_f, end_f in zip(starts, ends):
                        start_s = int(start_f * samples_per_frame)
                        end_s = min(len(speech), int(end_f * samples_per_frame))
                        segment = speech[start_s:end_s]
                        if segment.size < int(0.2 * sample_rate):
                            continue
                        nbests = self.asr(segment)
                        text = nbests[0][0] if nbests else ""
                        if text.strip():
                            turns.append(
                                SpeakerTurn(
                                    speaker=f"Speaker {spk_idx + 1}",
                                    start_sec=round(start_s / float(sample_rate), 2),
                                    end_sec=round(end_s / float(sample_rate), 2),
                                    text=text.strip(),
                                )
                            )
                turns.sort(key=lambda t: t.start_sec)
                if not turns:
                    nbests = self.asr(speech)
                    text = nbests[0][0] if nbests else ""
                    if text.strip():
                        turns.append(
                            SpeakerTurn(
                                speaker="Speaker 1",
                                start_sec=0.0,
                                end_sec=round(len(speech) / float(sample_rate), 2),
                                text=text.strip(),
                            )
                        )
            return turns

        # Case B: DiarizeSpeech or mock returns separated 1D audio tracks
        if isinstance(diar_outputs, (list, tuple)):
            for idx, track in enumerate(diar_outputs):
                if track is None:
                    continue
                segment = np.asarray(track, dtype=np.float32).squeeze()
                if segment.size == 0:
                    continue
                nbests = self.asr(segment)
                text = nbests[0][0] if nbests else ""
                duration = round(len(segment) / float(sample_rate), 2)
                turns.append(
                    SpeakerTurn(
                        speaker=f"Speaker {idx + 1}",
                        start_sec=0.0,
                        end_sec=duration,
                        text=text.strip(),
                    )
                )

        return turns
