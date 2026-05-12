from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


LANGUAGE_CODES = {
    "hindi": "hi",
    "hinglish": "hi",
    "kannada": "kn",
}


@dataclass(frozen=True)
class ManifestRow:
    audio_file: str
    condition: str
    language: str
    localities: tuple[str, ...]
    ground_truth: str

    @property
    def asr_language_code(self) -> str:
        return LANGUAGE_CODES.get(self.language.strip().lower(), self.language.strip().lower())


@dataclass(frozen=True)
class TranscriptionResult:
    model: str
    audio_file: str
    hypothesis: str
    latency_ms: float
    error: str = ""


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def recordings_dir(root: Path | None = None) -> Path:
    return (root or project_root()) / "recordings"


def load_manifest(path: str | Path) -> list[ManifestRow]:
    manifest_path = Path(path)
    with manifest_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"audio_file", "condition", "language", "localities", "ground_truth"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest missing columns: {', '.join(sorted(missing))}")

        rows = []
        for raw in reader:
            localities = tuple(x.strip() for x in raw["localities"].split("|") if x.strip())
            rows.append(
                ManifestRow(
                    audio_file=raw["audio_file"].strip(),
                    condition=raw["condition"].strip().lower(),
                    language=raw["language"].strip().lower(),
                    localities=localities,
                    ground_truth=raw["ground_truth"].strip(),
                )
            )
    return rows


def existing_audio_rows(rows: Iterable[ManifestRow], audio_dir: str | Path) -> list[ManifestRow]:
    base = Path(audio_dir)
    return [row for row in rows if (base / row.audio_file).exists()]


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value

