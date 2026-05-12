# AI4Bharat Shrutilipi Notes

Shrutilipi is a labelled ASR corpus from AI4Bharat mined from All India Radio news bulletins. The Hugging Face dataset card lists audio/text parquet data across Indic languages including Hindi and Kannada.

Access is gated on Hugging Face. To use it in this benchmark, the account owner needs to:

1. Open `https://huggingface.co/datasets/ai4bharat/Shrutilipi`.
2. Accept the dataset access conditions.
3. Create or reuse a Hugging Face access token.
4. Export it locally as `HF_TOKEN`.
5. Run Shrutilipi sampling in an environment with enough disk space.

Local status from this workspace:

- The dataset metadata endpoint is reachable.
- The dataset is marked `gated: auto`.
- A Hugging Face token with accepted access can fetch parquet shards.
- One Hindi parquet shard was cached locally.
- A 25-row Hindi metadata sample was generated at `data/shrutilipi/hindi_sample_manifest.csv`.
- 25 Hindi audio samples were extracted to `data/shrutilipi/hindi_audio`.
- Deepgram was benchmarked on the 25-sample slice at `results/shrutilipi_deepgram_results.csv`.
- Summary files were written to `analysis/shrutilipi_model_summary.csv` and `analysis/shrutilipi_worst_examples.csv`.
- Full-corpus audio transcription/evaluation is not complete.
- The local disk is tight, so full-corpus sampling should run in Colab or after freeing local disk.

Suggested benchmark use:

- Stream a small Hindi or Kannada sample rather than downloading the full dataset.
- Use 20 to 50 short samples as a general ASR sanity slice.
- Keep the custom Bengaluru locality recordings as the primary business-specific benchmark.

Local sample command:

```bash
HF_TOKEN="..." .venv/bin/python -m pipeline.sample_shrutilipi --language hindi --limit 25
```
