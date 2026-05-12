from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

from .common import ManifestRow, TranscriptionResult


DEFAULT_MODEL_ID = "openai/whisper-large-v3"


@lru_cache(maxsize=2)
def _pipeline(model_id: str = DEFAULT_MODEL_ID):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    )
    model.to(device)
    processor = AutoProcessor.from_pretrained(model_id)
    return pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch_dtype,
        device=device,
    )


def transcribe(audio_path: str | Path, row: ManifestRow) -> TranscriptionResult:
    model_id = os.getenv("WHISPER_MODEL_ID", DEFAULT_MODEL_ID)
    started = time.perf_counter()
    try:
        pipe = _pipeline(model_id)
        result = pipe(
            str(audio_path),
            generate_kwargs={
                "language": row.asr_language_code,
                "task": "transcribe",
            },
        )
        latency_ms = (time.perf_counter() - started) * 1000
        return TranscriptionResult("whisper_large_v3", row.audio_file, result.get("text", ""), latency_ms)
    except Exception as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        return TranscriptionResult("whisper_large_v3", row.audio_file, "", latency_ms, str(exc))

