PYTHON ?= python

.PHONY: install test records summaries consistency second-revision second-revision-data third-revision third-revision-data tables figures paper

install:            ## package with analysis and test extras
	$(PYTHON) -m pip install -e ".[analysis,test]"

test:               ## unit tests (record- and data-level checks run when available)
	$(PYTHON) -m pytest -q

records:            ## download and verify the run records from Zenodo into records/
	bash scripts/fetch_records.sh

summaries:          ## all statistical summaries from the run records (about 10 minutes on a laptop)
	cd analysis && $(PYTHON) export_cells.py && $(PYTHON) estimators.py && $(PYTHON) gate_validation.py \
	  && $(PYTHON) determinants.py && $(PYTHON) breadth.py && $(PYTHON) original_study.py \
	  && $(PYTHON) hardware_consistency.py

consistency:        ## test-context consistency (needs the GIFT-Eval data)
	cd analysis && $(PYTHON) test_context_consistency.py

second-revision:    ## second-revision summaries from the run records (about 10 minutes on a laptop)
	cd analysis/second_revision && $(PYTHON) export_cells.py && $(PYTHON) reanalyses.py && $(PYTHON) new_sources.py \
	  && $(PYTHON) calibration_equivalence.py && $(PYTHON) helix_budget.py && $(PYTHON) evaluator_checks.py

second-revision-data: ## second-revision analyses of the data (needs the GIFT-Eval data, data/new and PyTorch)
	cd analysis/second_revision && $(PYTHON) calibration_baseline.py && $(PYTHON) reconstruction.py \
	  && $(PYTHON) rows_vs_penalty.py

third-revision:     ## third-revision summaries from the run records (a few minutes on a laptop)
	cd analysis/third_revision && $(PYTHON) export_cells.py && $(PYTHON) gate_variants.py

third-revision-data: ## third-revision analyses of the data (needs the GIFT-Eval data, data/new and PyTorch)
	cd analysis/third_revision && $(PYTHON) deployed_guarantee.py && $(PYTHON) covariance_stability.py \
	  && $(PYTHON) failure_combinations.py && $(PYTHON) fit_cost.py

tables:             ## LaTeX tables from results/summaries
	cd analysis && $(PYTHON) tables.py
	cd analysis/second_revision && $(PYTHON) tables.py
	cd analysis/third_revision && $(PYTHON) tables.py

figures:            ## Figures 1-5 and Supplementary Fig. S7 from results/
	$(PYTHON) analysis/figures/fig1_method.py && $(PYTHON) analysis/figures/figures.py
	cd analysis/second_revision && $(PYTHON) figure_s7.py

paper: summaries second-revision third-revision tables figures
