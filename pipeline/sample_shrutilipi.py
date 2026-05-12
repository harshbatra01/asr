from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import pyarrow.parquet as pq
import requests


DATASET_BASE_URL = "https://huggingface.co/datasets/ai4bharat/Shrutilipi/resolve/main"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample metadata rows from AI4Bharat Shrutilipi.")
    parser.add_argument("--language", default="hindi")
    parser.add_argument("--shard", default="train-00000-of-00196.parquet")
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--cache-dir", default="data/shrutilipi")
    parser.add_argument("--output", default="data/shrutilipi/hindi_sample_manifest.csv")
    parser.add_argument("--hf-token-env", default="HF_TOKEN")
    return parser.parse_args()


def download_shard(url: str, target: Path, token: str) -> None:
    if target.exists() and target.stat().st_size > 0:
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {token}"}
    with requests.get(url, headers=headers, stream=True, timeout=120) as response:
        response.raise_for_status()
        with target.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def sample_rows(shard_path: Path, limit: int) -> list[dict[str, object]]:
    parquet = pq.ParquetFile(shard_path)
    rows: list[dict[str, object]] = []
    columns = ["text", "duration", "lang"]
    for batch in parquet.iter_batches(batch_size=limit, columns=columns):
        data = batch.to_pylist()
        rows.extend(data)
        if len(rows) >= limit:
            break
    return rows[:limit]


def main() -> None:
    args = parse_args()
    token = os.getenv(args.hf_token_env)
    if not token:
        raise SystemExit(f"Missing {args.hf_token_env}. Export a Hugging Face token with Shrutilipi access.")

    shard_url = f"{DATASET_BASE_URL}/{args.language}/{args.shard}"
    shard_path = Path(args.cache_dir) / args.language / args.shard
    output_path = Path(args.output)

    download_shard(shard_url, shard_path, token)
    rows = sample_rows(shard_path, args.limit)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["sample_id", "language", "duration", "text"])
        writer.writeheader()
        for index, row in enumerate(rows, start=1):
            writer.writerow(
                {
                    "sample_id": f"{args.language}_{index:03d}",
                    "language": row.get("lang", args.language),
                    "duration": row.get("duration", ""),
                    "text": row.get("text", ""),
                }
            )

    print(f"Wrote {len(rows)} rows to {output_path}")
    print(f"Cached shard at {shard_path}")


if __name__ == "__main__":
    main()
