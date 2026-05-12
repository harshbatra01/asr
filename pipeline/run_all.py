from __future__ import annotations

import argparse
import csv
import importlib
from pathlib import Path
from typing import Callable

from .common import ManifestRow, existing_audio_rows, load_manifest, project_root, recordings_dir


Runner = Callable[[Path, ManifestRow], object]


RUNNER_MODULES = {
    "deepgram": "pipeline.run_deepgram",
    "openai": "pipeline.run_openai",
    "whisper": "pipeline.run_whisper",
    "indic": "pipeline.run_indicwhisper",
    "assemblyai": "pipeline.run_assemblyai",
}


FIELDNAMES = [
    "model",
    "audio_file",
    "condition",
    "language",
    "localities",
    "ground_truth",
    "hypothesis",
    "wer",
    "cer",
    "entity_hit",
    "entity_score",
    "latency_ms",
    "error",
]


def parse_args() -> argparse.Namespace:
    root = project_root()
    parser = argparse.ArgumentParser(description="Run ASR shootout models and compute metrics.")
    parser.add_argument("--manifest", default=str(root / "metadata.csv"))
    parser.add_argument("--audio-dir", default=str(recordings_dir(root)))
    parser.add_argument("--output", default=str(root / "results" / "results.csv"))
    parser.add_argument(
        "--models",
        nargs="+",
        default=["deepgram", "whisper", "indic"],
        choices=sorted(RUNNER_MODULES),
    )
    parser.add_argument("--entity-threshold", type=int, default=85)
    parser.add_argument("--dry-run", action="store_true", help="Validate manifest and audio presence only.")
    return parser.parse_args()


def build_result_row(result, manifest_row: ManifestRow, entity_threshold: int) -> dict[str, object]:
    from .metrics import compute_metrics

    metrics = compute_metrics(
        manifest_row.ground_truth,
        result.hypothesis,
        manifest_row.localities,
        entity_threshold=entity_threshold,
    )
    return {
        "model": result.model,
        "audio_file": manifest_row.audio_file,
        "condition": manifest_row.condition,
        "language": manifest_row.language,
        "localities": "|".join(manifest_row.localities),
        "ground_truth": manifest_row.ground_truth,
        "hypothesis": result.hypothesis,
        "wer": round(metrics.wer, 4),
        "cer": round(metrics.cer, 4),
        "entity_hit": int(metrics.entity_hit),
        "entity_score": round(metrics.entity_score, 2),
        "latency_ms": round(result.latency_ms, 1),
        "error": result.error,
    }


def load_runner(name: str) -> Runner:
    module = importlib.import_module(RUNNER_MODULES[name])
    return module.transcribe


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest)
    audio_dir = Path(args.audio_dir)
    output_path = Path(args.output)

    rows = load_manifest(manifest_path)
    present_rows = existing_audio_rows(rows, audio_dir)
    missing = [row.audio_file for row in rows if row not in present_rows]

    print(f"Manifest rows: {len(rows)}")
    print(f"Audio files present: {len(present_rows)}")
    if missing:
        print("Missing audio files:")
        for name in missing:
            print(f"  - {name}")

    if args.dry_run:
        return

    if not present_rows:
        raise SystemExit("No audio files found. Add recordings or run with --dry-run.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()

        for row in present_rows:
            audio_path = audio_dir / row.audio_file
            for model_name in args.models:
                print(f"Running {model_name}: {row.audio_file}")
                result = load_runner(model_name)(audio_path, row)
                writer.writerow(build_result_row(result, row, args.entity_threshold))
                f.flush()

    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
