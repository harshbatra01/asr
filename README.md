# ASR Shootout

Manifest-driven benchmark for Bengaluru locality-name extraction across 4 ASR models (Deepgram Nova-2, OpenAI Whisper API, Whisper Large v3, AI4Bharat IndicWhisper).

Report: `asr report/ASR Report.md`

Key output artifacts (checked in as demo data):

- `results/model_summary.csv`
- `results/ehr_strict_vs_alias.csv`
- `results/openai_whisper_results.csv`
- `results/whisper_large_v3_results.csv`
- `results/indicwhisper_results.csv`
- `analysis/model_summary.csv`
- `analysis/ehr_strict_vs_alias.csv`
- `analysis/ehr_strict_vs_alias.png`
- `analysis/wer_cer_by_model.png`
- `analysis/latency_by_model.png`

## 1. Add Audio

Drop recordings into `recordings/`. Preferred format is 16 kHz mono WAV:

```bash
ffmpeg -i input.m4a -ac 1 -ar 16000 recordings/audio_01_koramangala_quiet.wav
```

Then update `metadata.csv`. The manifest is the source of truth for audio path, condition, language, target locality names, and ground-truth transcript.

Batch convert a folder of imported phone recordings:

```bash
python -m pipeline.convert_audio /path/to/imported_audio --out-dir recordings
```

Export one transcript text file per manifest row:

```bash
python -m pipeline.export_transcripts --manifest metadata.csv --out-dir transcripts
```

## 2. Install

```bash
cd asr_shootout
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For Whisper / Indic local inference:

```bash
pip install -r requirements-local-asr.txt
```

If you are using Colab or a CUDA machine, install the PyTorch build that matches the runtime if needed.

For optional Shrutilipi dataset sampling, see `shrutilipi_notes.md`. The dataset is gated on Hugging Face and needs `HF_TOKEN` after access approval.

## 3. Configure APIs

Deepgram:

```bash
export DEEPGRAM_API_KEY="..."
```

Optional AssemblyAI:

```bash
export ASSEMBLYAI_API_KEY="..."
```

## 4. Run

Dry-run the manifest:

```bash
cd asr_shootout
make dry-run
```

Run selected models:

```bash
python -m pipeline.run_all --manifest metadata.csv --models deepgram openai --output results/results.csv
```

Defaults:

- `whisper`: `openai/whisper-large-v3`
- `indic`: `ai4bharat/indic-conformer-600m-multilingual`

To test a specific IndicWhisper checkpoint instead:

```bash
export INDIC_ASR_MODEL_ID="your-org/your-indic-whisper-checkpoint"
python -m pipeline.run_all --models indic
```

Generate demo output CSVs (no API calls):

```bash
make openai-results
```

## 5. Analyze

```bash
python analysis/analyze_results.py --results results/results.csv --out-dir analysis
```

This prints model-level and slice-level tables and writes charts for the report.

Entity Hit Rate is transliteration-aware for the Bengaluru locality benchmark. The matcher uses explicit aliases in `pipeline/normalization.py`, so Devanagari or spaced variants such as `इंदिरा नगर` for `Indiranagar` count as entity hits while remaining auditable.
