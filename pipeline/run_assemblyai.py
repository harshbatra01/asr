from __future__ import annotations

import time
from pathlib import Path

import requests

from .common import ManifestRow, TranscriptionResult, require_env


BASE_URL = "https://api.assemblyai.com/v2"


def transcribe(audio_path: str | Path, row: ManifestRow, timeout_s: int = 600) -> TranscriptionResult:
    api_key = require_env("ASSEMBLYAI_API_KEY")
    headers = {"authorization": api_key}
    started = time.perf_counter()
    try:
        with Path(audio_path).open("rb") as f:
            upload = requests.post(f"{BASE_URL}/upload", headers=headers, data=f, timeout=timeout_s)
        upload.raise_for_status()

        transcript_request = {
            "audio_url": upload.json()["upload_url"],
            "language_code": row.asr_language_code,
        }
        created = requests.post(
            f"{BASE_URL}/transcript",
            headers={**headers, "content-type": "application/json"},
            json=transcript_request,
            timeout=timeout_s,
        )
        created.raise_for_status()
        transcript_id = created.json()["id"]

        while True:
            poll = requests.get(f"{BASE_URL}/transcript/{transcript_id}", headers=headers, timeout=timeout_s)
            poll.raise_for_status()
            payload = poll.json()
            if payload["status"] == "completed":
                latency_ms = (time.perf_counter() - started) * 1000
                return TranscriptionResult("assemblyai", row.audio_file, payload.get("text", ""), latency_ms)
            if payload["status"] == "error":
                raise RuntimeError(payload.get("error", "AssemblyAI transcription failed"))
            time.sleep(3)
    except Exception as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        return TranscriptionResult("assemblyai", row.audio_file, "", latency_ms, str(exc))

