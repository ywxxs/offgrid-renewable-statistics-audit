# OffGrid-AI — AI for Science: off-grid energy systems.
# One-command reproduction of all results.
#
# Usage:
#   make all      # download -> clean -> indicators -> models -> figures -> docs
#   make data     # data acquisition + panel construction
#   make models   # forecast, anomaly, storage, causal, simulator
#   make figures  # every figure (png + svg)
#   make test     # pytest suite
#
# Requires Python 3.10+ with the packages in requirements.txt.
# The IRENA raw files are downloaded by 01_download.py when absent; the IRENA
# media CDN (-/media/...) is publicly reachable even though irena.org itself
# is bot-protected.

PY := python

.PHONY: all data models figures docs test clean status

all: data models figures docs test status

data:
	$(PY) src/01_download.py
	$(PY) src/02_clean.py
	$(PY) src/03_indicators.py
	$(PY) src/07_llm_extract.py
	$(PY) src/08_meta_science.py
	$(PY) src/09_physical.py
	$(PY) src/10_nightlights.py
	$(PY) src/18_extraction_errors.py

models:
	$(PY) src/04_predict.py
	$(PY) src/05_anomaly.py
	$(PY) src/06_storage.py
	$(PY) src/11_causal.py
	$(PY) src/12_sdg7_sprint.py
	$(PY) src/16_anomaly_fusion.py
	$(PY) src/17_storage_uncertainty.py
	$(PY) src/19_revision_early_warning.py
	$(PY) src/20_causal_sprint.py
	$(PY) src/22_stock_flow.py
	$(PY) src/23_scope_rebase.py
	$(PY) src/24_application_sectors.py
	$(PY) src/25_mse_undercount.py
	$(PY) src/26_mint_reconciliation.py
	$(PY) src/27_beneficiaries_frontier.py
	$(PY) src/28_thermal_biogas.py
	$(PY) src/29_convergence_theil.py
	$(PY) src/30_bass_diffusion.py
	$(PY) src/31_scm_policy.py
	$(PY) src/32_tune_models.py
	$(PY) src/33_reliable_capacity.py
	$(PY) src/34_viirs_validation.py
	$(PY) src/35_technology_sensitivity.py
	$(PY) src/36_vintage_sigma.py
	$(PY) src/37_active_pathway.py
	$(PY) src/38_viirs_subnational.py
	$(PY) src/39_capacity_factor.py

figures:
	$(PY) src/13_visualize.py
	$(PY) src/21_evidence_chain.py

docs:
	$(PY) src/14_report.py

test:
	$(PY) -m pytest tests/ -q

status:
	$(PY) src/15_status.py

clean:
	rm -rf figures/*.png figures/*.svg tables/*.csv
