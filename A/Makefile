# On Windows use `make` (if installed) or run the scripts directly in run_all.STAGES order

PYTHON ?= python

all: download clean_data validate reconcile dqi capacity meta mirror_audit pxweb source_notes public_flows beneficiary_uncertainty spi sdg7 rupture inequality bint multivintage revision_forecast tune fusion global_timeseries claims visualize refit rag test

data: download clean_data

download:
	$(PYTHON) src/01_download.py

clean_data:
	$(PYTHON) src/02_clean.py

validate:
	$(PYTHON) src/03_validate.py

reconcile:
	$(PYTHON) src/04_reconcile.py

dqi:
	$(PYTHON) src/05_dqi_uncertainty.py

capacity:
	$(PYTHON) src/06_capacity_value.py

meta:
	$(PYTHON) src/07_revision_meta.py

mirror_audit:
	$(PYTHON) src/21_mirror_audit.py

pxweb:
	$(PYTHON) src/25_pxweb_official.py

source_notes:
	$(PYTHON) src/26_source_notes.py

public_flows:
	$(PYTHON) src/22_public_flows.py

beneficiary_uncertainty:
	$(PYTHON) src/23_beneficiary_uncertainty.py

spi:
	$(PYTHON) src/24_spi_covariate.py

sdg7:
	$(PYTHON) src/08_sdg7_ladder.py

rupture:
	$(PYTHON) src/09_rupture_penumbra.py

inequality:
	$(PYTHON) src/10_inequality.py

bint:
	$(PYTHON) src/13_b_integration.py

multivintage:
	$(PYTHON) src/14_multivintage.py

revision_forecast:
	$(PYTHON) src/16_revision_forecast.py

tune:
	$(PYTHON) src/20_tune_models.py

fusion:
	$(PYTHON) src/17_fusion_lineage.py

global_timeseries:
	$(PYTHON) src/18_global_timeseries.py

claims:
	$(PYTHON) src/15_lineage_claims.py

visualize:
	$(PYTHON) src/11_visualize.py

refit:
	$(PYTHON) src/19_figure_refit.py

rag:
	$(PYTHON) src/12_rag_demo.py

test:
	$(PYTHON) -m pytest tests/ -q

clean:
	$(PYTHON) -c "from pathlib import Path; [p.unlink() for p in Path('tables').glob('*.csv')]; [p.unlink() for p in Path('figures').glob('*.png')]; [p.unlink() for p in Path('figures').glob('*.svg')]"

.PHONY: all data download clean clean_data validate reconcile dqi capacity meta mirror_audit pxweb source_notes public_flows beneficiary_uncertainty spi sdg7 rupture inequality bint multivintage revision_forecast tune fusion global_timeseries claims visualize refit rag test
