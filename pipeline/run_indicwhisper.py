from __future__ import annotations

import os
import time
from functools import lru_cache
from pathlib import Path

import torch
import torchaudio
from transformers import AutoModel

from .common import ManifestRow, TranscriptionResult


DEFAULT_MODEL_ID = "ai4bharat/indic-conformer-600m-multilingual"
TARGET_SAMPLE_RATE = 16000


@lru_cache(maxsize=1)
def _model(model_id: str = DEFAULT_MODEL_ID):
    model = AutoModel.from_pretrained(model_id, trust_remote_code=True)
    if torch.cuda.is_available() and hasattr(model, "to"):
        model = model.to("cuda")
    return model


def _load_audio(path: str | Path) -> torch.Tensor:
    wav, sample_rate = torchaudio.load(str(path))
    wav = torch.mean(wav, dim=0, keepdim=True)
    if sample_rate != TARGET_SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(
            orig_freq=sample_rate,
            new_freq=TARGET_SAMPLE_RATE,
        )
        wav = resampler(wav)
    if torch.cuda.is_available():
        wav = wav.to("cuda")
    return wav


def transcribe(audio_path: str | Path, row: ManifestRow) -> TranscriptionResult:
    model_id = os.getenv("INDIC_ASR_MODEL_ID", DEFAULT_MODEL_ID)
    decoding = os.getenv("INDIC_ASR_DECODING", "ctc")
    model_name = "indic_asr"
    started = time.perf_counter()
    try:
        model = _model(model_id)
        wav = _load_audio(audio_path)
        transcript = model(wav, row.asr_language_code, decoding)
        latency_ms = (time.perf_counter() - started) * 1000
        return TranscriptionResult(model_name, row.audio_file, str(transcript), latency_ms)
    except Exception as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        return TranscriptionResult(model_name, row.audio_file, "", latency_ms, str(exc))

