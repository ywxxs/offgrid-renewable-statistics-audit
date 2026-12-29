# IRENA RePipeline - end-to-end pipeline.
# `make all` runs the full workflow from raw download to figures and the
# AI-assisted narrative.  Targets are idempotent: re-running skips
# unchanged downloads and recomputes the rest.
#
# Windows note: this Makefile is written tab-indented as standard; on Windows
# use `make` (e.g. via chocolatey/WSL) or run the identical verified workflow:
#   python run_all.py

PY      ?= python
SRC     := src/01_download.py src/02_clean.py src/03_analyze.py src/04_visualize.py src/llm_summary.py
RAWD    := data/raw
PROCD   := data/processed

.PHONY: all data analyze figures narrative verify test refresh clean help
.DEFAULT_GOAL := all

all: data analyze figures narrative verify
	@echo "[make] pipeline complete: tables/ figures/ docs/"

data:
	$(PY) src/01_download.py

analyze: data
	$(PY) src/02_clean.py
	$(PY) src/03_analyze.py
	$(PY) src/claim_c2_falsification.py
	$(PY) src/claim_c6_sensitivity.py

figures: analyze
	$(PY) src/04_visualize.py

narrative: figures
	$(PY) src/llm_summary.py

verify:
	$(PY) run_all.py --verify-only

test:
	$(PY) -m pytest tests/ -q

# re-download every raw source and recompute all derived artefacts
refresh:
	$(PY) run_all.py --force

clean:
	@echo "Removing derived outputs (raw downloads retained)."
	rm -rf $(PROCD)/*.parquet $(PROCD)/*.csv $(PROCD)/*.json
	rm -rf tables/*.csv tables/*.json
	rm -rf figures/*.png figures/*.svg figures/*.json
	rm -rf docs/AI_SUMMARY.md

help:
	@echo "Targets: all (default) | data | analyze | figures | narrative | verify | test | refresh | clean"
