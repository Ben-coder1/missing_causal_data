# Project shortcuts. Run from the repository root: `make help`.
# Simulation commands run inside simulations/; RESULTS is relative to it.
#
# Override any variable on the command line, e.g.
#   make study-small STUDY=M1 JOBS=8
#   make ml-small LEARNER=gbm CROSSFIT=0

PY       ?= python3
JOBS     ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
STUDY    ?= table3
STUDIES  ?= table3
LEARNER  ?= rf
CROSSFIT ?= 5
RESULTS  ?= results
SIM      := cd simulations &&

.PHONY: help install test smoke study-small study summarize profile ml-small clean-results

help:
	@echo "make install       install Python dependencies"
	@echo "make test          unit tests (about 2 minutes)"
	@echo "make smoke         4 datasets x 10 bootstraps for STUDY ($(STUDY)): checks the pipeline end to end"
	@echo "make study-small   reduced scale: 100 datasets x 100 bootstraps for each of STUDIES ($(STUDIES))"
	@echo "make study         the paper's scale: 1,000 datasets x 1,000 bootstraps for each of STUDIES (days on a laptop)"
	@echo "make summarize     rebuild tables and heatmaps for every run in $(RESULTS)/"
	@echo "make profile       cProfile each method and draw the runtime heatmap"
	@echo "make ml-small      step 3: ML pi models (LEARNER=$(LEARNER), CROSSFIT=$(CROSSFIT)), 100 datasets, EIF-based CIs"
	@echo "Variables: JOBS=$(JOBS) STUDY=$(STUDY) STUDIES='$(STUDIES)' LEARNER CROSSFIT RESULTS"

install:
	$(PY) -m pip install -r simulations/requirements.txt

test:
	$(SIM) $(PY) -m unittest discover -s tests -v

smoke:
	$(SIM) $(PY) run_study.py --study $(STUDY) --scale smoke --jobs $(JOBS) --out $(RESULTS)
	$(SIM) $(PY) summarize.py $(RESULTS)/$(STUDY)_smoke

study-small:
	@cd simulations && for s in $(STUDIES); do \
		$(PY) run_study.py --study $$s --scale small --jobs $(JOBS) --out $(RESULTS) || exit 1; \
		$(PY) summarize.py $(RESULTS)/$${s}_small || exit 1; \
	done

study:
	@cd simulations && for s in $(STUDIES); do \
		$(PY) run_study.py --study $$s --scale full --jobs $(JOBS) --out $(RESULTS) || exit 1; \
		$(PY) summarize.py $(RESULTS)/$${s}_full || exit 1; \
	done

summarize:
	@cd simulations && for d in $(RESULTS)/*/; do \
		if [ -f $$d/raw.csv ]; then $(PY) summarize.py $$d || exit 1; fi; \
	done

profile:
	$(SIM) $(PY) profile_methods.py --scenario III --n 2500 --repeats 20 --out $(RESULTS)/profile

ml-small:
	$(SIM) $(PY) run_study.py --study $(STUDY) --reps 100 --boot 0 --learner $(LEARNER) \
		--crossfit $(CROSSFIT) --jobs $(JOBS) --out $(RESULTS)
	$(SIM) $(PY) summarize.py $(RESULTS)/$(STUDY)_r100_b0_$(LEARNER)$(if $(filter-out 0,$(CROSSFIT)),_cf$(CROSSFIT),)

clean-results:
	$(SIM) rm -rf $(RESULTS)/*_smoke
