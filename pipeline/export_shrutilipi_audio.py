from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path

import pyarrow.parquet as pq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Shrutilipi audio/text rows for ASR benchmarking.")
    parser.add_argument("--shard", default="data/shrutilipi/hindi/train-00000-of-00196.parquet")
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--audio-dir", default="data/shrutilipi/hindi_audio")
    parser.add_argument("--manifest", default="data/shrutilipi/hindi_benchmark_manifest.csv")
    return parser.parse_args()


def read_rows(shard_path: Path, limit: int) -> list[dict[str, object]]:
    parquet = pq.ParquetFile(shard_path)
    rows: list[dict[str, object]] = []
    for batch in parquet.iter_batches(batch_size=limit, columns=["audio_filepath", "text", "duration", "lang"]):
        rows.extend(batch.to_pylist())
        if len(rows) >= limit:
            break
    return rows[:limit]


def convert_flac_to_wav(source: Path, target: Path) -> None:
    subprocess.run(
        ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(source), str(target)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def main() -> None:
    args = parse_args()
    shard_path = Path(args.shard)
    audio_dir = Path(args.audio_dir)
    manifest_path = Path(args.manifest)
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    rows = read_rows(shard_path, args.limit)
    manifest_rows = []
    for index, row in enumerate(rows, start=1):
        audio = row["audio_filepath"]
        flac_path = audio_dir / f"shrutilipi_hi_{index:03d}.flac"
        wav_path = audio_dir / f"shrutilipi_hi_{index:03d}.wav"
        flac_path.write_bytes(audio["bytes"])
        convert_flac_to_wav(flac_path, wav_path)
        manifest_rows.append(
            {
                "audio_file": wav_path.name,
                "condition": "shrutilipi_air_news",
                "language": "hindi",
                "localities": "",
                "ground_truth": row["text"],
            }
        )

    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["audio_file", "condition", "language", "localities", "ground_truth"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Wrote {len(manifest_rows)} audio files to {audio_dir}")
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()

