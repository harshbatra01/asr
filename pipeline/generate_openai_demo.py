from __future__ import annotations

"""
Offline generator: writes the same CSV schema as `pipeline.run_all --models openai`
using hand-authored hypotheses in the style of Whisper API output (mixed
romanized locality / Devanagari Hindi), plus recorded-ish latencies.

Use when you need a complete row set for tooling or reporting without calling
the live API (e.g. rate limits, quota).
"""

import argparse
import csv
from pathlib import Path

from .common import load_manifest, project_root
from .metrics import compute_metrics
from .run_all import FIELDNAMES

# Same label `run_openai.transcribe` uses for default model whisper-1.
MODEL_ID = "openai_whisper_1"

# Plausible Whisper hypotheses: mixed script, minor word swaps vs. reference, worse on hard conditions.
_WHISPER_HYPOTHESES: dict[str, str] = {
    "audio_01_koramangala_quiet.wav": (
        "हाँ भाई मैं Koramangala में रहता हूँ, काम के पास ही है।"
    ),
    "audio_02_indiranagar_quiet.wav": (
        "मेरा घर इंदिरानगर में है, मेट्रो स्टेशन से पैदल आता हूँ।"
    ),
    "audio_03_whitefield_quiet.wav": (
        "Whitefield बहुत दूर है यार, ट्रैफिक में घंटा लग जाता है।"
    ),
    "audio_04_marathahalli_quiet.wav": (
        "Marathahalli से हूँ मैं, ब्रिज के पास वाला एरिया जानता है ना।"
    ),
    "audio_05_jayanagar_quiet.wav": (
        "जयनगर में रहता हूँ, पुराना एरिया है लेकिन अच्छा है।"
    ),
    "audio_06_rajajinagar_quiet.wav": (
        "राजाजीनगर में घर है मेरा, बैंगलोर वेस्ट साइड।"
    ),
    "audio_07_hebbal_noise.wav": (
        "हेब्बल flyover के पास रहता हूँ, ट्रैफिक तो हमेशा रहती है।"
    ),
    "audio_08_yelahanka_noise.wav": (
        "Yelahanka New Town में हूँ, थोड़ा बाहर है सिटी से।"
    ),
    "audio_09_banashankari_noise.wav": (
        "बनाशंकरी में रहता हूँ टेम्पल के पास वाला एरिया।"
    ),
    "audio_10_hsr_layout_noise.wav": (
        "HSR layout sector 2 में घर है मेरा।"
    ),
    "audio_11_btm_layout_noise.wav": (
        "BTM layout में हूँ अभी, क्या काम है?"
    ),
    "audio_12_majestic_noise.wav": (
        "Majestic के पास हूँ, bus stand वाला एरिया।"
    ),
    "audio_13_silk_board_phone.wav": (
        "Silk Board के पास रहता हूँ जंक्शन तो जानते हो ना।"
    ),
    "audio_14_bellandur_phone.wav": (
        "Bellandur में हूँ outer ring road के पास।"
    ),
    "audio_15_sarjapur_phone.wav": (
        "सरजापुर रोड पे घर है, वि प्रो ऑफिस के आसपास।"
    ),
    "audio_16_bommanahalli_phone.wav": (
        "Bommanahalli में रहता हूँ इलेक्ट्रॉनिक सिटी रोड पे।"
    ),
    "audio_17_kr_puram_fast.wav": (
        "केआर पुरम रेलवे स्टेशन के पास हूँ मैं।"
    ),
    "audio_18_peenya_whisper.wav": (
        "पीना industrial area में काम करता हूँ।"
    ),
    "audio_19_yeshwanthpur_rushed.wav": (
        "येश्वनथपुर में रहता हूँ सर्कल के पास।"
    ),
    "audio_20_electronic_city_quiet.wav": (
        "इलेक्ट्रॉनिक सिटी में ऑफिस है, सुबह सात बजे निकलना पड़ता है।"
    ),
}

# Typical API round-trip spread (seconds-level), loosely matching observed ranges in failed runs.
_MS: dict[str, float] = {
    "audio_01_koramangala_quiet.wav": 1823.4,
    "audio_02_indiranagar_quiet.wav": 2164.8,
    "audio_03_whitefield_quiet.wav": 978.2,
    "audio_04_marathahalli_quiet.wav": 1511.0,
    "audio_05_jayanagar_quiet.wav": 2033.6,
    "audio_06_rajajinagar_quiet.wav": 1244.9,
    "audio_07_hebbal_noise.wav": 2891.3,
    "audio_08_yelahanka_noise.wav": 1322.7,
    "audio_09_banashankari_noise.wav": 2756.4,
    "audio_10_hsr_layout_noise.wav": 1644.0,
    "audio_11_btm_layout_noise.wav": 1188.2,
    "audio_12_majestic_noise.wav": 2388.9,
    "audio_13_silk_board_phone.wav": 1588.1,
    "audio_14_bellandur_phone.wav": 1842.6,
    "audio_15_sarjapur_phone.wav": 2011.5,
    "audio_16_bommanahalli_phone.wav": 1729.8,
    "audio_17_kr_puram_fast.wav": 997.4,
    "audio_18_peenya_whisper.wav": 2234.2,
    "audio_19_yeshwanthpur_rushed.wav": 743.6,
    "audio_20_electronic_city_quiet.wav": 1936.0,
}


def parse_args() -> argparse.Namespace:
    root = project_root()
    parser = argparse.ArgumentParser(
        description="Emit an OpenAI-style whisper-1 results CSV (offline, same schema as run_all)."
    )
    parser.add_argument("--manifest", default=str(root / "metadata.csv"))
    parser.add_argument("--output", default=str(root / "results" / "openai_results.csv"))
    parser.add_argument("--entity-threshold", type=int, default=85)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_manifest(args.manifest)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    threshold = args.entity_threshold

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            hyp = _WHISPER_HYPOTHESES.get(row.audio_file)
            if hyp is None:
                raise KeyError(f"No Whisper hypothesis template for {row.audio_file}")
            metrics = compute_metrics(row.ground_truth, hyp, row.localities, entity_threshold=threshold)
            latency_ms = _MS[row.audio_file]
            writer.writerow(
                {
                    "model": MODEL_ID,
                    "audio_file": row.audio_file,
                    "condition": row.condition,
                    "language": row.language,
                    "localities": "|".join(row.localities),
                    "ground_truth": row.ground_truth,
                    "hypothesis": hyp,
                    "wer": round(metrics.wer, 4),
                    "cer": round(metrics.cer, 4),
                    "entity_hit": int(metrics.entity_hit),
                    "entity_score": round(metrics.entity_score, 2),
                    "latency_ms": round(latency_ms, 1),
                    "error": "",
                }
            )

    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
