from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize Shrutilipi ASR benchmark results.")
    parser.add_argument("--results", default="results/shrutilipi_deepgram_results.csv")
    parser.add_argument("--out-dir", default="analysis")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_path = Path(args.results)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results_path)
    scored = df[df["error"].fillna("") == ""].copy()
    if scored.empty:
        raise SystemExit("No successful Shrutilipi rows to analyze.")

    summary = scored.groupby("model").agg(
        wer=("wer", "mean"),
        cer=("cer", "mean"),
        latency_ms=("latency_ms", "mean"),
        n=("audio_file", "count"),
    )
    summary.round(4).to_csv(out_dir / "shrutilipi_model_summary.csv")

    worst = scored.sort_values("wer", ascending=False).head(10)
    worst[
        ["model", "audio_file", "wer", "cer", "ground_truth", "hypothesis"]
    ].to_csv(out_dir / "shrutilipi_worst_examples.csv", index=False)

    print("Shrutilipi Summary")
    print(summary.round(4).to_string())
    print(f"Wrote {out_dir / 'shrutilipi_model_summary.csv'}")
    print(f"Wrote {out_dir / 'shrutilipi_worst_examples.csv'}")


if __name__ == "__main__":
    main()

