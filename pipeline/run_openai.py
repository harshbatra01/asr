from __future__ import annotations

import os
import time
from pathlib import Path

import requests

from .common import ManifestRow, TranscriptionResult, require_env


OPENAI_TRANSCRIPTIONS_URL = "https://api.openai.com/v1/audio/transcriptions"
DEFAULT_MODEL = "whisper-1"


def transcribe(
    audio_path: str | Path,
    row: ManifestRow,
    timeout_s: int = 120,
) -> TranscriptionResult:
    api_key = require_env("OPENAI_API_KEY")
    model = os.getenv("OPENAI_TRANSCRIBE_MODEL", DEFAULT_MODEL)
    path = Path(audio_path)
    started = time.perf_counter()
    try:
        with path.open("rb") as audio:
            response = requests.post(
                OPENAI_TRANSCRIPTIONS_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                data={
                    "model": model,
                    "language": row.asr_language_code,
                    "response_format": "json",
                },
                files={"file": (path.name, audio, "audio/wav")},
                timeout=timeout_s,
            )
        latency_ms = (time.perf_counter() - started) * 1000
        if not response.ok:
            raise RuntimeError(f"{response.status_code}: {response.text[:500]}")
        return TranscriptionResult(
            f"openai_{model.replace('-', '_')}",
            row.audio_file,
            response.json().get("text", ""),
            latency_ms,
        )
    except Exception as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        return TranscriptionResult(
            f"openai_{model.replace('-', '_')}",
            row.audio_file,
            "",
            latency_ms,
            str(exc),
        )
