"""FastAPI web server and HTML UI for Smart Meeting Minutes Generator."""

import sqlite3
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from pipeline import MeetingMinutesPipeline, SpeakerTurn

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"
DB_PATH = BASE_DIR / "meeting_history.db"

MODEL_PRESETS: Dict[str, Dict[str, str]] = {
    "english_standard": {
        "label": "English Meeting (LibriSpeech Transformer + Diarizer)",
        "diar": "Yushi Ueda/mini_librispeech_diar_train_diar_raw_max_epoch20_valid.acc.best",
        "asr": "Shinji Watanabe/librispeech_asr_train_asr_transformer_e18_raw_bpe_sp_valid.acc.best",
        "note": "Recommended for English meetings on CPU. Downloads pretrained weights on first run.",
    },
    "multilingual_owsm": {
        "label": "Multilingual (OWSM CTC v4 + Diarizer)",
        "diar": "Yushi Ueda/mini_librispeech_diar_train_diar_raw_max_epoch20_valid.acc.best",
        "asr": "espnet/owsm_ctc_v4_1B",
        "note": "Supports multiple languages; requires more RAM/compute.",
    },
    "custom": {
        "label": "Custom ESPnet Zoo Tags",
        "diar": "",
        "asr": "",
        "note": "Enter any compatible ESPnet Zoo or Hugging Face model tags.",
    },
}

app = FastAPI(title="Smart Meeting Minutes Generator")
_PIPELINE_CACHE: Dict[Tuple[str, str, str, int], MeetingMinutesPipeline] = {}


def init_db() -> None:
    """Create SQLite history table if it does not exist."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS meetings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                minutes_text TEXT NOT NULL
            )
            """
        )


def save_meeting(filename: str, minutes_text: str) -> int:
    """Persist generated meeting minutes to SQLite and return the new row ID."""
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            "INSERT INTO meetings (created_at, filename, minutes_text) VALUES (?, ?, ?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), filename, minutes_text),
        )
        return int(cursor.lastrowid)


def fetch_meetings(limit: int = 25) -> List[Dict[str, object]]:
    """Fetch recent saved meetings ordered newest-first."""
    with sqlite3.connect(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT id, created_at, filename, minutes_text FROM meetings ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [
        {"id": r[0], "created_at": r[1], "filename": r[2], "minutes_text": r[3]}
        for r in rows
    ]


def delete_meeting(meeting_id: int) -> bool:
    """Delete a saved meeting record by ID."""
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute("DELETE FROM meetings WHERE id = ?", (meeting_id,))
        return cursor.rowcount > 0


def get_pipeline(
    diar_tag: str, asr_tag: str, device: str, num_spk: int = 2
) -> MeetingMinutesPipeline:
    """Return a cached MeetingMinutesPipeline instance."""
    key = (diar_tag, asr_tag, device, num_spk)
    if key not in _PIPELINE_CACHE:
        _PIPELINE_CACHE[key] = MeetingMinutesPipeline(
            diar_model_tag=diar_tag,
            asr_model_tag=asr_tag,
            device=device,
            num_spk=num_spk,
        )
    return _PIPELINE_CACHE[key]


def format_minutes_markdown(turns: List[SpeakerTurn], filename: str) -> str:
    """Format speaker turns as Markdown minutes."""
    lines = [
        f"# Meeting Minutes — {filename}",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]
    for turn in turns:
        lines.append(f"- **{turn.speaker}** ({turn.start_sec}s - {turn.end_sec}s): {turn.text}")
    return "\n".join(lines)


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/")
def serve_index() -> FileResponse:
    """Serve the pure HTML/CSS/JS frontend."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
def get_config() -> Dict[str, object]:
    """Return presets and hardware capability info."""
    return {
        "cuda_available": torch.cuda.is_available(),
        "default_device": "cuda" if torch.cuda.is_available() else "cpu",
        "presets": MODEL_PRESETS,
    }


@app.get("/api/history")
def list_history() -> Dict[str, object]:
    """Return saved meeting minutes from SQLite."""
    return {"meetings": fetch_meetings()}


@app.delete("/api/history/{meeting_id}")
def remove_history(meeting_id: int) -> Dict[str, bool]:
    """Delete a meeting record by ID."""
    if not delete_meeting(meeting_id):
        raise HTTPException(status_code=404, detail="Meeting record not found.")
    return {"deleted": True}


@app.post("/api/generate")
async def generate_minutes(
    audio: UploadFile = File(...),
    diar_tag: str = Form(...),
    asr_tag: str = Form(...),
    device: str = Form("cpu"),
    num_spk: int = Form(2),
) -> Dict[str, object]:
    """Run speaker diarization + ASR on an uploaded WAV file."""
    if not audio.filename or not audio.filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Please upload a valid .wav audio file.")
    if not diar_tag.strip() or not asr_tag.strip():
        raise HTTPException(
            status_code=400, detail="Both Diarization and ASR model tags are required."
        )
    if device == "cuda" and not torch.cuda.is_available():
        raise HTTPException(
            status_code=400,
            detail="CUDA GPU is not available on this machine. Switch Compute Device to 'cpu'.",
        )

    tmp_path = None
    try:
        content = await audio.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        pipeline = get_pipeline(diar_tag.strip(), asr_tag.strip(), device, num_spk=num_spk)
        turns = pipeline.process_audio(tmp_path)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Processing failed: {exc}") from exc
    finally:
        if tmp_path and Path(tmp_path).exists():
            Path(tmp_path).unlink(missing_ok=True)

    minutes_md = format_minutes_markdown(turns, audio.filename)
    saved_id = save_meeting(audio.filename, minutes_md) if turns else None

    return {
        "filename": audio.filename,
        "saved_id": saved_id,
        "minutes_markdown": minutes_md,
        "turns": [
            {
                "speaker": t.speaker,
                "start_sec": t.start_sec,
                "end_sec": t.end_sec,
                "text": t.text,
            }
            for t in turns
        ],
    }


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8501, reload=False)
