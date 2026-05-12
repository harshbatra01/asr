from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


AUDIO_SUFFIXES = {".m4a", ".mp3", ".wav", ".flac", ".aac"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert raw audio files to 16 kHz mono WAV.")
    parser.add_argument("input_dir", help="Directory containing raw audio files.")
    parser.add_argument("--out-dir", default="recordings")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs = sorted(path for path in input_dir.iterdir() if path.suffix.lower() in AUDIO_SUFFIXES)
    if not inputs:
        raise SystemExit(f"No audio files found in {input_dir}")

    for source in inputs:
        target = out_dir / f"{source.stem}.wav"
        if target.exists() and not args.overwrite:
            print(f"Skipping existing {target}")
            continue

        command = [
            "ffmpeg",
            "-y" if args.overwrite else "-n",
            "-i",
            str(source),
            "-ac",
            "1",
            "-ar",
            "16000",
            str(target),
        ]
        print(f"Converting {source.name} -> {target.name}")
        subprocess.run(command, check=True)

    print(f"Done. WAV files are in {out_dir}")


if __name__ == "__main__":
    main()

