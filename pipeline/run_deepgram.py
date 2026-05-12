from __future__ import annotations

import time
from pathlib import Path

import requests

from .common import ManifestRow, TranscriptionResult, require_env


DEEPGRAM_URL = "https://api.deepgram.com/v1/listen"


def transcribe(
    audio_path: str | Path,
    row: ManifestRow,
    model: str = "nova-2",
    timeout_s: int = 120,
) -> TranscriptionResult:
    api_key = require_env("DEEPGRAM_API_KEY")
    path = Path(audio_path)
    params = {
        "model": model,
        "language": row.asr_language_code,
        "smart_format": "true",
        "punctuate": "true",
    }
    headers = {
        "Authorization": f"Token {api_key}",
        "Content-Type": "audio/wav",
    }

    started = time.perf_counter()
    try:
        with path.open("rb") as f:
            response = requests.post(
                DEEPGRAM_URL,
                params=params,
                headers=headers,
                data=f,
                timeout=timeout_s,
            )
        latency_ms = (time.perf_counter() - started) * 1000
        response.raise_for_status()
        payload = response.json()
        transcript = (
            payload.get("results", {})
            .get("channels", [{}])[0]
            .get("alternatives", [{}])[0]
            .get("transcript", "")
        )
        return TranscriptionResult("deepgram_nova2", row.audio_file, transcript, latency_ms)
    except Exception as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        return TranscriptionResult("deepgram_nova2", row.audio_file, "", latency_ms, str(exc))

