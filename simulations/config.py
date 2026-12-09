"""Study definitions and run scales.

A study is a grid of scenarios x specifications x methods. Scales set the
number of simulated datasets (reps) and bootstrap resamples (boot); the
paper's design is the 'full' scale.
"""

from dgp.families import SAMPLE_SIZES

STUDIES = {
    # Main paper, Table 3.
    'table3': {
        'scenarios': ['I', 'II', 'III'],
        'specs': ['correct', 'misspecified_outcome', 'misspecified_exposure'],
        'methods': ['CC', 'MI', 'ICE', 'IPW', 'TMLE'],
    },
}
# Table 3 without MI, which takes most of the run time (50 imputations per fit).
STUDIES['table3_no_mi'] = dict(STUDIES['table3'], methods=['CC', 'ICE', 'IPW', 'TMLE'])

# The D1-D4 families (dgp/families.py): TMLE only; logistic_main, spline logistic (main
# effects, two-way and three-way interactions) pi models.
_FAMILY_CELLS = [f'{f}-{s}' for f in ('D1', 'D2', 'D3', 'D4') for s in ('I', 'IA', 'IB')]
_FAMILY_STUDY = {'specs': ['main_effects', 'true_outcome'], 'methods': ['TMLE'],
                 'learners': ['logistic_main', 'spline', 'spline_int2', 'spline_int3']}
STUDIES.update({
    'families': dict(_FAMILY_STUDY, scenarios=_FAMILY_CELLS),
    'families_positivity': dict(_FAMILY_STUDY, scenarios=['D2-I', 'D2-I-pos2', 'D2-I-pos3']),
    'families_missing': dict(_FAMILY_STUDY, scenarios=['D2-I-miss15', 'D2-I', 'D2-I-miss50']),
    # Sample-size dial: one run folder per n in SAMPLE_SIZES.
    'families_n': dict(_FAMILY_STUDY, scenarios=['D2-I', 'D4-I'], sizes=list(SAMPLE_SIZES)),
    # Missingness shape crossed with exposure shape (IA and IB): linear or
    # nonlinear exposure x linear or nonlinear missingness, outcome linear.
    'families_missing_shape': dict(_FAMILY_STUDY, scenarios=[
        name for s in ('IA', 'IB')
        for name in (f'D1-{s}', f'D1-{s}-nlmiss', f'D2-{s}-linmiss', f'D2-{s}')]),
})
# The families study with cross-fitted TMLE-A/B (5 folds): alongside the
# in-sample fits, and on its own.
STUDIES['families_tmle_and_cv'] = dict(STUDIES['families'], methods=['TMLE', 'CVTMLE'])
STUDIES['families_cv_only'] = dict(STUDIES['families'], methods=['CVTMLE'])

SCALES = {
    'full': {'reps': 1000, 'boot': 1000, 'n': 2500},   # the paper's design
    'small': {'reps': 100, 'boot': 100, 'n': 2500},    # make study-small
    'smoke': {'reps': 4, 'boot': 10, 'n': 2500},       # make smoke
    # Family-study runs that are not compared with the authors' R code: fewer
    # datasets, no bootstrap (MI keeps m = 50).
    'fast': {'reps': 500, 'boot': 0, 'n': 2500},
}

DEFAULT_N = 2500        # run names add the sample size when it differs
MIN_BOOT_SUCCESS = .95  # share of resamples that must succeed for an interval
ESTIMAND_A = 1          # E(Y^{a=1}), as in the paper
BASE_SEED = 20231201
