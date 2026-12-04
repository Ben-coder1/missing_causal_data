# Project shortcuts. Run from the repository root: `make help`.
# Simulation commands run inside simulations/; RESULTS is relative to it.
#
# Override any variable on the command line, e.g.
#   make study-small STUDY=M1 JOBS=8
#   make ml-small LEARNER=gbm

PY       ?= python3
JOBS     ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
STUDY    ?= table3
STUDIES  ?= table3
STEP4    ?= step4 step4_positivity step4_missing step4_n step4_missing_shape
LEARNER  ?= mlp
RESULTS  ?= results
SIM      := cd simulations &&

.PHONY: help install test smoke study-small study fast summarize profile ml-small compare-original clean-results

help:
	@echo "make install       install Python dependencies"
	@echo "make test          unit tests (about 2 minutes)"
	@echo "make smoke         4 datasets x 10 bootstraps for STUDY ($(STUDY)): checks the pipeline end to end"
	@echo "make study-small   reduced scale: 100 datasets x 100 bootstraps for each of STUDIES ($(STUDIES))"
	@echo "make study         the paper's scale: 1,000 datasets x 1,000 bootstraps for each of STUDIES (days on a laptop)"
	@echo "make fast          step 4: 500 datasets, no bootstrap, for each of STEP4 ($(STEP4))"
	@echo "make summarize     rebuild tables and heatmaps for every run in $(RESULTS)/"
	@echo "make profile       cProfile each method and draw the runtime heatmap"
	@echo "make ml-small      step 3: ML pi models (LEARNER=$(LEARNER)) for TMLE, 100 datasets, EIF-based CIs"
	@echo "make compare-original  the package vs the authors' R code on their own datasets (needs R)"
	@echo "Variables: JOBS=$(JOBS) STUDY=$(STUDY) STUDIES='$(STUDIES)' STEP4 LEARNER RESULTS"

install:
	$(PY) -m pip install -r simulations/requirements.txt

test:
	$(SIM) $(PY) -m unittest discover -s tests -v

smoke:
	$(SIM) $(PY) run_study.py --study $(STUDY) --scale smoke --jobs $(JOBS) --out $(RESULTS)

study-small:
	@cd simulations && for s in $(STUDIES); do \
		$(PY) run_study.py --study $$s --scale small --jobs $(JOBS) --out $(RESULTS) || exit 1; \
	done

study:
	@cd simulations && for s in $(STUDIES); do \
		$(PY) run_study.py --study $$s --scale full --jobs $(JOBS) --out $(RESULTS) || exit 1; \
	done

fast:
	@cd simulations && for s in $(STEP4); do \
		$(PY) run_study.py --study $$s --scale fast --jobs $(JOBS) --out $(RESULTS) || exit 1; \
	done

summarize:
	@cd simulations && for d in $(RESULTS)/*/; do \
		if [ -f $$d/raw.csv ]; then $(PY) summarize.py $$d || exit 1; fi; \
	done

profile:
	$(SIM) $(PY) profile_methods.py --scenario III --n 2500 --repeats 20 --out $(RESULTS)/profile

ml-small:
	$(SIM) $(PY) run_study.py --study $(STUDY) --reps 100 --boot 0 --learner $(LEARNER) \
		--methods TMLE --jobs $(JOBS) --out $(RESULTS)

compare-original:
	cd simulations/compare_to_original && Rscript export_R.R data 1000 && \
		Rscript export_R.R estimates 1000 && \
		$(PY) run_package.py --reps 1000 --jobs $(JOBS) && $(PY) compare.py

clean-results:
	$(SIM) rm -rf $(RESULTS)/*_smoke $(RESULTS)/*_smoke_n*
