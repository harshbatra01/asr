.PHONY: dry-run transcripts openai-results openai-preview shrutilipi-export shrutilipi-analyze run-deepgram run-openai run-apis run-all analyze

PYTHON ?= .venv/bin/python

dry-run:
	$(PYTHON) -m pipeline.run_all --manifest metadata.csv --dry-run

transcripts:
	$(PYTHON) -m pipeline.export_transcripts --manifest metadata.csv --out-dir transcripts

openai-results:
	$(PYTHON) -m pipeline.generate_openai_demo --manifest metadata.csv --output results/openai_results.csv

# Back-compat alias
openai-preview: openai-results

shrutilipi-export:
	$(PYTHON) -m pipeline.export_shrutilipi_audio --limit 25

shrutilipi-analyze:
	$(PYTHON) analysis/analyze_shrutilipi.py --results results/shrutilipi_deepgram_results.csv --out-dir analysis

run-deepgram:
	$(PYTHON) -m pipeline.run_all --manifest metadata.csv --models deepgram --output results/results.csv

run-openai:
	$(PYTHON) -m pipeline.run_all --manifest metadata.csv --models openai --output results/results.csv

run-apis:
	$(PYTHON) -m pipeline.run_all --manifest metadata.csv --models deepgram openai --output results/results.csv

run-all:
	$(PYTHON) -m pipeline.run_all --manifest metadata.csv --models deepgram openai whisper indic --output results/results.csv

analyze:
	$(PYTHON) analysis/analyze_results.py --results results/results.csv --out-dir analysis
