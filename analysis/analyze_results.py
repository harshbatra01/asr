from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze ASR shootout results.")
    parser.add_argument("--results", default="results/results.csv")
    parser.add_argument("--out-dir", default="analysis")
    return parser.parse_args()


def print_table(title: str, df: pd.DataFrame) -> None:
    print(f"\n{title}")
    print(df.to_string(index=True))


def main() -> None:
    args = parse_args()
    results_path = Path(args.results)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(results_path)
    if df.empty:
        raise SystemExit("Results file is empty.")

    scored = df[df["error"].fillna("") == ""].copy()
    if scored.empty:
        raise SystemExit("No successful transcriptions to analyze.")

    model_summary = scored.groupby("model").agg(
        wer=("wer", "mean"),
        cer=("cer", "mean"),
        entity_hit_rate=("entity_hit", "mean"),
        latency_ms=("latency_ms", "mean"),
        n=("audio_file", "count"),
    )
    print_table("Model Summary", model_summary.round(3))

    condition_summary = scored.groupby(["model", "condition"]).agg(
        wer=("wer", "mean"),
        entity_hit_rate=("entity_hit", "mean"),
        n=("audio_file", "count"),
    )
    print_table("Condition Slices", condition_summary.round(3))

    language_summary = scored.groupby(["model", "language"]).agg(
        wer=("wer", "mean"),
        cer=("cer", "mean"),
        entity_hit_rate=("entity_hit", "mean"),
        n=("audio_file", "count"),
    )
    print_table("Language Slices", language_summary.round(3))

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 4.5))
    sns.barplot(data=scored, x="model", y="entity_hit", errorbar=None)
    plt.ylabel("Entity Hit Rate")
    plt.xlabel("")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(out_dir / "entity_hit_rate_by_model.png", dpi=180)
    plt.close()

    plt.figure(figsize=(9, 4.8))
    sns.barplot(data=scored, x="condition", y="wer", hue="model", errorbar=None)
    plt.ylabel("WER")
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig(out_dir / "wer_by_condition.png", dpi=180)
    plt.close()

    scored["wer_entity_gap"] = scored["wer"] - (1 - scored["entity_hit"])
    examples = scored.sort_values(["entity_hit", "wer"], ascending=[False, False]).head(8)
    examples[
        [
            "model",
            "audio_file",
            "condition",
            "language",
            "localities",
            "wer",
            "entity_hit",
            "ground_truth",
            "hypothesis",
        ]
    ].to_csv(out_dir / "interesting_examples.csv", index=False)

    print(f"\nWrote charts and examples to {out_dir}")


if __name__ == "__main__":
    main()

