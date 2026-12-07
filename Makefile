# Project shortcuts. Run from the repository root: `make help`.
# Simulation commands run inside simulations/; RESULTS is relative to it.
#
# Override any variable on the command line, e.g.
#   make study-small STUDY=M1 JOBS=8
#   make ml-small LEARNER=logistic_main

PY       ?= python3
JOBS     ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
STUDY    ?= table3
STUDIES  ?= table3
FAMILY_STUDIES ?= families families_positivity families_missing families_n families_missing_shape
LEARNER  ?= spline
RESULTS  ?= results
SIM      := cd simulations &&

.PHONY: help install test smoke study-small study study-families study-families-boot study-families-boot-with-cv study-families-boot-cv study-many-covariates study-many-covariates-t5 study-many-covariates-large-n table3-no-mi-small table3-no-mi summarize profile ml-small compare-original clean-results

help:
	@echo "make install       install Python dependencies"
	@echo "make test          unit tests (about 2 minutes)"
	@echo "make smoke         4 datasets x 10 bootstraps for STUDY ($(STUDY)): checks the pipeline end to end"
	@echo "make study-small   reduced scale: 100 datasets x 100 bootstraps for each of STUDIES ($(STUDIES))"
	@echo "make study         the paper's scale: 1,000 datasets x 1,000 bootstraps for each of STUDIES (days on a laptop)"
	@echo "make study-families the D1-D4 family studies: 500 datasets, no bootstrap, for each of FAMILY_STUDIES"
	@echo "make study-families-boot  families only: 100 datasets x 100 bootstraps (about 3 hours)"
	@echo "make study-families-boot-with-cv  families: TMLE-A/B and CV-TMLE-A/B, 100 x 100"
	@echo "make study-families-boot-cv  families: CV-TMLE-A/B only, 100 x 100"
	@echo "make study-many-covariates  ten covariates at n = 100: TMLE-A and CV-TMLE-A, 500 datasets, no bootstrap"
	@echo "make study-many-covariates-t5  the same with heavy-tailed (t5) covariates, at n = 100 and 500"
	@echo "make study-many-covariates-large-n  ten covariates at n = 5,000 and 10,000 with an MLP: 250 datasets, no HAL, no bootstrap"
	@echo "make table3-no-mi-small  Table 3 without MI: 100 datasets x 100 bootstraps (a few minutes)"
	@echo "make table3-no-mi  Table 3 without MI at the paper's scale: 1,000 x 1,000 (about 6 hours)"
	@echo "make summarize     rebuild tables and heatmaps for every run in $(RESULTS)/"
	@echo "make profile       cProfile each method and draw the runtime heatmap"
	@echo "make ml-small      ML pi models (LEARNER=$(LEARNER)) for TMLE, 100 datasets, EIF-based CIs"
	@echo "make compare-original  the package vs the authors' R code on their own datasets (needs R)"
	@echo "Variables: JOBS=$(JOBS) STUDY=$(STUDY) STUDIES='$(STUDIES)' FAMILY_STUDIES LEARNER RESULTS"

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

study-families:
	@cd simulations && for s in $(FAMILY_STUDIES); do \
		$(PY) run_study.py --study $$s --scale noboot --jobs $(JOBS) --out $(RESULTS) || exit 1; \
	done

study-families-boot:
	$(SIM) $(PY) run_study.py --study families --scale small --jobs $(JOBS) --out $(RESULTS)

study-families-boot-with-cv:
	$(SIM) $(PY) run_study.py --study families_with_cv --scale small --jobs $(JOBS) --out $(RESULTS)

study-families-boot-cv:
	$(SIM) $(PY) run_study.py --study families_cv --scale small --jobs $(JOBS) --out $(RESULTS)

study-many-covariates:
	$(SIM) $(PY) run_study.py --study many_covariates --scale noboot --jobs $(JOBS) --out $(RESULTS)

study-many-covariates-t5:
	$(SIM) $(PY) run_study.py --study many_covariates_t5 --scale noboot --jobs $(JOBS) --out $(RESULTS)

study-many-covariates-large-n:
	$(SIM) $(PY) run_study.py --study many_covariates_large_n --reps 250 --boot 0 --jobs $(JOBS) --out $(RESULTS)

table3-no-mi-small:
	$(SIM) $(PY) run_study.py --study table3_no_mi --scale small --jobs $(JOBS) --out $(RESULTS)

table3-no-mi:
	$(SIM) $(PY) run_study.py --study table3_no_mi --scale full --jobs $(JOBS) --out $(RESULTS)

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
