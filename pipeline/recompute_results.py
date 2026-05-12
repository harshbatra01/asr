from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .metrics import compute_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recompute WER/CER/EHR columns for an existing results CSV.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output")
    parser.add_argument("--entity-threshold", type=int, default=85)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path

    with input_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames or []

    for row in rows:
        localities = tuple(x.strip() for x in row["localities"].split("|") if x.strip())
        metrics = compute_metrics(
            row["ground_truth"],
            row["hypothesis"],
            localities,
            entity_threshold=args.entity_threshold,
        )
        row["wer"] = round(metrics.wer, 4)
        row["cer"] = round(metrics.cer, 4)
        row["entity_hit"] = int(metrics.entity_hit)
        row["entity_score"] = round(metrics.entity_score, 2)

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Recomputed metrics for {len(rows)} rows in {output_path}")


if __name__ == "__main__":
    main()
