from __future__ import annotations

import argparse
from pathlib import Path

from .common import load_manifest, project_root


def parse_args() -> argparse.Namespace:
    root = project_root()
    parser = argparse.ArgumentParser(description="Export ground-truth transcript .txt files from metadata.csv.")
    parser.add_argument("--manifest", default=str(root / "metadata.csv"))
    parser.add_argument("--out-dir", default=str(root / "transcripts"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_manifest(args.manifest)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    expected_paths = {out_dir / f"{Path(row.audio_file).stem}.txt" for row in rows}
    for stale_path in out_dir.glob("*.txt"):
        if stale_path not in expected_paths:
            stale_path.unlink()

    for row in rows:
        transcript_path = out_dir / f"{Path(row.audio_file).stem}.txt"
        transcript_path.write_text(row.ground_truth + "\n", encoding="utf-8")

    print(f"Wrote {len(rows)} transcripts to {out_dir}")


if __name__ == "__main__":
    main()
