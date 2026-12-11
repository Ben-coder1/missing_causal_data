.PHONY: all install test test-package smoke paper-replication paper-replication-boot paper-replication-boot-small paper-replication-no-mi paper-replication-no-mi-boot paper-replication-no-mi-boot-small families families-boot families-cv-boot families-cv-only-boot many-covariates many-covariates-t5 many-covariates-large-n summarize visualize tmle-learner compare-original clean clean-smoke full_clean

PY      ?= python3
JOBS    ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
STUDY   ?= paper_replication
LEARNER ?= spline

# Code each step reads: a change reruns that step (and the steps after it).
# CONFIG holds every study choice (studies, scales, MI, CV folds, learner
# defaults, ...): it is a prerequisite of every run, summary and plot.
CONFIG     := simulations/config.py
PACKAGE    := $(wildcard missing_tmle/src/missing_tmle/*.py)
SIMULATION := $(CONFIG) $(PACKAGE) simulations/run_study.py simulations/_package.py $(wildcard simulations/dgp/*.py simulations/methods/*.py simulations/nuisance/*.py)
SUMMARIZE  := $(CONFIG) simulations/summarize.py simulations/paper_values.py
RUN        := cd simulations && $(PY) run_study.py --jobs $(JOBS) --out results --no-summarize --restart-finished

# A run that finished before is rerun from scratch (its _complete file, then its folders, are removed first).
# A run with no _complete file yet resumes from its raw.csv if it was interrupted, unless its
# settings or code changed since; run_study.py starts it over if they changed, or if the
# folder already holds a finished run (--restart-finished).
FRESH = if [ -f $@ ]; then rm -f $@; rm -rf $(1); fi

all: paper-replication families many-covariates many-covariates-t5 many-covariates-large-n summarize visualize

install:
	$(PY) -m pip install -r simulations/requirements.txt

test:
	cd simulations && $(PY) -m unittest discover -s tests -v

test-package:
	cd missing_tmle && $(PY) -m pytest

#Always run when called: a quick end-to-end check (4 datasets x 10 bootstraps of STUDY)
smoke:
	rm -rf simulations/results/*/$(STUDY)_smoke* simulations/results/$(STUDY)_smoke*
	cd simulations && $(PY) run_study.py --study $(STUDY) --scale smoke --jobs $(JOBS) --out results
	rm -f .summarize_complete .visualize_complete

# ---- paper replication (Table 3) ----

paper-replication: .paper_replication_complete

.paper_replication_complete: $(SIMULATION)
	$(call FRESH,simulations/results/paper_replication/paper_replication_r1000_b0)
	$(RUN) --study paper_replication --scale r1000_b0
	rm -f .summarize_complete .visualize_complete
	touch .paper_replication_complete

paper-replication-boot: .paper_replication_boot_complete

.paper_replication_boot_complete: $(SIMULATION)
	$(call FRESH,simulations/results/paper_replication/paper_replication_paper)
	$(RUN) --study paper_replication --scale paper
	rm -f .summarize_complete .visualize_complete
	touch .paper_replication_boot_complete

paper-replication-boot-small: .paper_replication_boot_small_complete

.paper_replication_boot_small_complete: $(SIMULATION)
	$(call FRESH,simulations/results/paper_replication/paper_replication_r100_b100)
	$(RUN) --study paper_replication --scale r100_b100
	rm -f .summarize_complete .visualize_complete
	touch .paper_replication_boot_small_complete

paper-replication-no-mi: .paper_replication_no_mi_complete

.paper_replication_no_mi_complete: $(SIMULATION)
	$(call FRESH,simulations/results/paper_replication/paper_replication_no_mi_r1000_b0)
	$(RUN) --study paper_replication_no_mi --scale r1000_b0
	rm -f .summarize_complete .visualize_complete
	touch .paper_replication_no_mi_complete

paper-replication-no-mi-boot: .paper_replication_no_mi_boot_complete

.paper_replication_no_mi_boot_complete: $(SIMULATION)
	$(call FRESH,simulations/results/paper_replication/paper_replication_no_mi_paper)
	$(RUN) --study paper_replication_no_mi --scale paper
	rm -f .summarize_complete .visualize_complete
	touch .paper_replication_no_mi_boot_complete

paper-replication-no-mi-boot-small: .paper_replication_no_mi_boot_small_complete

.paper_replication_no_mi_boot_small_complete: $(SIMULATION)
	$(call FRESH,simulations/results/paper_replication/paper_replication_no_mi_r100_b100)
	$(RUN) --study paper_replication_no_mi --scale r100_b100
	rm -f .summarize_complete .visualize_complete
	touch .paper_replication_no_mi_boot_small_complete

# ---- D1-D4 families ----

families: .families_complete

.families_complete: $(SIMULATION)
	$(call FRESH,simulations/results/families/families_tmle_and_cv_r500_b0 simulations/results/families/families_positivity_r500_b0 simulations/results/families/families_missing_r500_b0 simulations/results/families/families_missing_shape_r500_b0 simulations/results/families/families_n_r500_b0)
	$(RUN) --study families_tmle_and_cv --scale r500_b0
	$(RUN) --study families_positivity --scale r500_b0
	$(RUN) --study families_missing --scale r500_b0
	$(RUN) --study families_n --scale r500_b0
	$(RUN) --study families_missing_shape --scale r500_b0
	rm -f .summarize_complete .visualize_complete
	touch .families_complete

families-boot: .families_boot_complete

.families_boot_complete: $(SIMULATION)
	$(call FRESH,simulations/results/families/families_r100_b100)
	$(RUN) --study families --scale r100_b100
	rm -f .summarize_complete .visualize_complete
	touch .families_boot_complete

families-cv-boot: .families_cv_boot_complete

.families_cv_boot_complete: $(SIMULATION)
	$(call FRESH,simulations/results/families/families_tmle_and_cv_r100_b100)
	$(RUN) --study families_tmle_and_cv --scale r100_b100
	rm -f .summarize_complete .visualize_complete
	touch .families_cv_boot_complete

families-cv-only-boot: .families_cv_only_boot_complete

.families_cv_only_boot_complete: $(SIMULATION)
	$(call FRESH,simulations/results/families/families_cv_only_r100_b100)
	$(RUN) --study families_cv_only --scale r100_b100
	rm -f .summarize_complete .visualize_complete
	touch .families_cv_only_boot_complete

# ---- ten covariates ----

many-covariates: .many_covariates_complete

.many_covariates_complete: $(SIMULATION)
	$(call FRESH,simulations/results/many_covariates/many_covariates_r500_b0_n100)
	$(RUN) --study many_covariates --scale r500_b0
	rm -f .summarize_complete .visualize_complete
	touch .many_covariates_complete

many-covariates-t5: .many_covariates_t5_complete

.many_covariates_t5_complete: $(SIMULATION)
	$(call FRESH,simulations/results/many_covariates/many_covariates_t5_r500_b0)
	$(RUN) --study many_covariates_t5 --scale r500_b0
	rm -f .summarize_complete .visualize_complete
	touch .many_covariates_t5_complete

many-covariates-large-n: .many_covariates_large_n_complete

.many_covariates_large_n_complete: $(SIMULATION)
	$(call FRESH,simulations/results/many_covariates/many_covariates_large_n_r250_b0)
	$(RUN) --study many_covariates_large_n --reps 250 --boot 0
	rm -f .summarize_complete .visualize_complete
	touch .many_covariates_large_n_complete

# ---- tables, heatmaps and violin plots for every run folder ----

RAW_RESULTS := $(shell find simulations/results -type f -name raw.csv 2>/dev/null)
PLOT_SETTINGS := $(wildcard $(patsubst %/raw.csv,%/settings.json,$(RAW_RESULTS)))

summarize: .summarize_complete

.summarize_complete: $(SUMMARIZE) $(wildcard simulations/dgp/*.py)
	cd simulations && for f in $$(find results -name raw.csv); do \
		$(PY) summarize.py $$(dirname $$f) || exit 1; \
	done
	touch .summarize_complete

visualize: .visualize_complete

.visualize_complete: simulations/visualize.py $(SUMMARIZE) $(wildcard simulations/dgp/*.py) $(RAW_RESULTS) $(PLOT_SETTINGS)
	cd simulations && $(PY) visualize.py
	touch .visualize_complete

#Always run when called: TMLE with ML pi models (LEARNER) on STUDY, 100 datasets
tmle-learner:
	cd simulations && $(PY) run_study.py --study $(STUDY) --reps 100 --boot 0 --learner $(LEARNER) \
		--methods TMLE --jobs $(JOBS) --out results
	rm -f .summarize_complete .visualize_complete

# ---- the package vs the authors' R code (needs R) ----

compare-original: .compare_original_complete

.compare_original_complete: $(SIMULATION) $(wildcard simulations/compare_to_original/*.R simulations/compare_to_original/*.py) $(shell find simulations/compare_to_original/original_R -name '*.R')
	mkdir -p simulations/compare_to_original/data simulations/compare_to_original/results
	cd simulations/compare_to_original && Rscript export_R.R data 1000
	cd simulations/compare_to_original && Rscript export_R.R estimates 1000
	cd simulations/compare_to_original && $(PY) run_package.py --reps 1000 --jobs $(JOBS)
	cd simulations/compare_to_original && $(PY) compare.py
	touch .compare_original_complete

# ---- cleaning (clean and clean-smoke keep the study results; full_clean deletes them) ----

clean:
	rm -f .*_complete

clean-smoke:
	rm -rf simulations/results/*/*_smoke* simulations/results/*_smoke*

# Deletes every run folder in simulations/results (raw.csv included, which git
# does not keep), so the next make reruns everything from scratch.
full_clean: clean
	rm -rf simulations/results/*
