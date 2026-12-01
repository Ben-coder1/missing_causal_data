"""Study definitions and run scales.

A study is a grid of scenarios x specifications x methods. Scales set the
number of simulated datasets (reps) and bootstrap resamples (boot); the
paper's design is the 'full' scale.
"""

STUDIES = {
    # Main paper, Table 3.
    'table3': {
        'scenarios': ['I', 'II', 'III'],
        'specs': ['correct', 'misspecified_outcome', 'misspecified_exposure'],
        'methods': ['CC', 'MI', 'ICE', 'IPW', 'TMLE'],
    },
}

SCALES = {
    'full': {'reps': 1000, 'boot': 1000, 'n': 2500},   # the paper's design
    'small': {'reps': 100, 'boot': 100, 'n': 2500},    # make study-small
    'smoke': {'reps': 4, 'boot': 10, 'n': 2500},       # make smoke
}

ESTIMAND_A = 1          # E(Y^{a=1}), as in the paper
BASE_SEED = 20231201
