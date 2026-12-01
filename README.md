# Smart Meeting Minutes Generator (BCA 3rd Year Project)

Standalone speech processing project extracted from ESPnet combining:
- **Speaker Diarization** (`espnet2.bin.diar_inference.DiarizeSpeech`)
- **Automatic Speech Recognition** (`espnet2.bin.asr_inference.Speech2Text`)
- **FastAPI + Editorial HTML UI + SQLite History** (`app.py`, `static/index.html`)

## Setup

> Recommended Python version: **3.12 or 3.13** (per ESPnet's `pyproject.toml`).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Verify Imports

```powershell
python -c "from espnet2.bin.diar_inference import DiarizeSpeech; from espnet2.bin.asr_inference import Speech2Text; print('Imports OK')"
```

## Run the Web App

```powershell
python app.py
```

Then open `http://127.0.0.1:8501` in your browser.

## Run Unit Tests

```powershell
pytest tests/test_pipeline.py
```
