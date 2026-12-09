# Project shortcuts. Run from the repository root: `make help`.
# Simulation commands run inside simulations/; RESULTS is relative to it.
#
# Override any variable on the command line, e.g.
#   make table3 STUDIES="table3_no_mi" JOBS=8
#   make tmle-learner LEARNER=logistic_main

PY       ?= python3
JOBS     ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
STUDY    ?= table3
STUDIES  ?= table3
FAMILY_STUDIES ?= families families_positivity families_missing families_n families_missing_shape
LEARNER  ?= spline
RESULTS  ?= results
SIM      := cd simulations &&

.PHONY: help install test smoke table3 table3-boot table3-boot-small table3-no-mi table3-no-mi-boot table3-no-mi-boot-small families families-boot families-cv-boot families-cv-only-boot many-covariates many-covariates-t5 many-covariates-large-n summarize tmle-learner compare-original clean-results

help:
	@echo "make install                 install Python dependencies"
	@echo "make test                    unit tests (about 15 seconds)"
	@echo "make smoke                   4 datasets x 10 bootstraps for STUDY ($(STUDY)): checks the pipeline end to end"
	@echo "make table3                  1,000 datasets, no bootstrap, for each of STUDIES ($(STUDIES)); TMLE gets EIF-based CIs"
	@echo "make table3-boot             the paper's scale: 1,000 datasets x 1,000 bootstraps for each of STUDIES (days on a laptop)"
	@echo "make table3-boot-small       100 datasets x 100 bootstraps for each of STUDIES"
	@echo "make table3-no-mi            Table 3 without MI: 1,000 datasets, no bootstrap"
	@echo "make table3-no-mi-boot       Table 3 without MI at the paper's scale: 1,000 x 1,000 (about 6 hours)"
	@echo "make table3-no-mi-boot-small Table 3 without MI: 100 datasets x 100 bootstraps (a few minutes)"
	@echo "make families                the D1-D4 family studies: 500 datasets, no bootstrap, for each of FAMILY_STUDIES"
	@echo "make families-boot           families only: 100 datasets x 100 bootstraps (about 3 hours)"
	@echo "make families-cv-boot        families: TMLE-A/B and CV-TMLE-A/B, 100 x 100"
	@echo "make families-cv-only-boot   families: CV-TMLE-A/B only, 100 x 100"
	@echo "make many-covariates         ten covariates at n = 100: TMLE-A and CV-TMLE-A, 500 datasets, no bootstrap"
	@echo "make many-covariates-t5      the same with heavy-tailed (t5) covariates, at n = 100 and 500"
	@echo "make many-covariates-large-n ten covariates at n = 5,000 and 10,000 with an MLP: 250 datasets, no bootstrap"
	@echo "make summarize               rebuild tables and heatmaps for every run in $(RESULTS)/"
	@echo "make tmle-learner            ML pi models (LEARNER=$(LEARNER)) for TMLE on STUDY, 100 datasets, EIF-based CIs"
	@echo "make compare-original        the package vs the authors' R code on their own datasets (needs R)"
	@echo "Variables: JOBS=$(JOBS) STUDY=$(STUDY) STUDIES='$(STUDIES)' FAMILY_STUDIES LEARNER RESULTS"

install:
	$(PY) -m pip install -r simulations/requirements.txt

test:
	$(SIM) $(PY) -m unittest discover -s tests -v

smoke:
	$(SIM) $(PY) run_study.py --study $(STUDY) --scale smoke --jobs $(JOBS) --out $(RESULTS)

table3:
	@cd simulations && for s in $(STUDIES); do \
		$(PY) run_study.py --study $$s --scale r1000_b0 --jobs $(JOBS) --out $(RESULTS) || exit 1; \
	done

table3-boot:
	@cd simulations && for s in $(STUDIES); do \
		$(PY) run_study.py --study $$s --scale paper --jobs $(JOBS) --out $(RESULTS) || exit 1; \
	done

table3-boot-small:
	@cd simulations && for s in $(STUDIES); do \
		$(PY) run_study.py --study $$s --scale r100_b100 --jobs $(JOBS) --out $(RESULTS) || exit 1; \
	done

table3-no-mi:
	$(SIM) $(PY) run_study.py --study table3_no_mi --scale r1000_b0 --jobs $(JOBS) --out $(RESULTS)

table3-no-mi-boot:
	$(SIM) $(PY) run_study.py --study table3_no_mi --scale paper --jobs $(JOBS) --out $(RESULTS)

table3-no-mi-boot-small:
	$(SIM) $(PY) run_study.py --study table3_no_mi --scale r100_b100 --jobs $(JOBS) --out $(RESULTS)

families:
	@cd simulations && for s in $(FAMILY_STUDIES); do \
		$(PY) run_study.py --study $$s --scale r500_b0 --jobs $(JOBS) --out $(RESULTS) || exit 1; \
	done

families-boot:
	$(SIM) $(PY) run_study.py --study families --scale r100_b100 --jobs $(JOBS) --out $(RESULTS)

families-cv-boot:
	$(SIM) $(PY) run_study.py --study families_tmle_and_cv --scale r100_b100 --jobs $(JOBS) --out $(RESULTS)

families-cv-only-boot:
	$(SIM) $(PY) run_study.py --study families_cv_only --scale r100_b100 --jobs $(JOBS) --out $(RESULTS)

many-covariates:
	$(SIM) $(PY) run_study.py --study many_covariates --scale r500_b0 --jobs $(JOBS) --out $(RESULTS)

many-covariates-t5:
	$(SIM) $(PY) run_study.py --study many_covariates_t5 --scale r500_b0 --jobs $(JOBS) --out $(RESULTS)

many-covariates-large-n:
	$(SIM) $(PY) run_study.py --study many_covariates_large_n --reps 250 --boot 0 --jobs $(JOBS) --out $(RESULTS)

summarize:
	@cd simulations && for d in $(RESULTS)/*/; do \
		if [ -f $$d/raw.csv ]; then $(PY) summarize.py $$d || exit 1; fi; \
	done

tmle-learner:
	$(SIM) $(PY) run_study.py --study $(STUDY) --reps 100 --boot 0 --learner $(LEARNER) \
		--methods TMLE --jobs $(JOBS) --out $(RESULTS)

compare-original:
	cd simulations/compare_to_original && Rscript export_R.R data 1000 && \
		Rscript export_R.R estimates 1000 && \
		$(PY) run_package.py --reps 1000 --jobs $(JOBS) && $(PY) compare.py

clean-results:
	$(SIM) rm -rf $(RESULTS)/*_smoke $(RESULTS)/*_smoke_n*
