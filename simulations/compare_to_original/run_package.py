"""Run the package's TMLEA / TMLEB on the authors' exported datasets.

Usage (from simulations/compare_to_original/):
    python run_package.py [--reps 1000] [--jobs 10]

Reads data/scenario_{I,II,III}.csv (from `Rscript export_R.R data`) and, for
each dataset and specification, fits the package's TMLE with exactly the glm
formulas of the authors' scripts (original_R/.../tmle.R, tmle_mis_out.R,
tmle_mis_ipw.R). Writes results/package_estimates.csv.

Package column layouts: the exposure and exposure_observed models see [LO, LM1, LM2]; the
confounder_observed model sees [LO]
(TMLE-A) or [LO, LM1[:k-1]] (TMLE-B stage k); the outcome model sees
[1, A, LO, LM1, LM2]; backward regressions see [1, LO, ...].
"""

import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from _package import TMLEA, TMLEB  # noqa: E402
from nuisance.working_models import (Columns, DesignGLMRegressor,  # noqa: E402
                            DesignLogisticClassifier, Saturated)

SPECS = ('correct', 'misspecified_outcome', 'misspecified_exposure')

# Their formulas, column indices in the package layouts above.
OUTCOME = {  # Y ~ A+LO+LM1+LM2+LM1*LM2+LM1*LO   |   Y ~ A+LO+I(LM1*LM2)
    'full': Columns([0, 1, 2, 3, 4], products=[(3, 4), (3, 2)]),
    'misspecified': Columns([0, 1, 2], products=[(3, 4)]),
}


def their_models(scenario, spec):
    """Model objects matching the authors' glm formulas for scenario x spec.

    Keyword arguments:
    scenario -- 'I', 'II' or 'III'.
    spec -- one of SPECS.

    Returns:
    dict with keys exposure, exposure_observed, confounder_observed, outcome, backward (unfitted).
    """
    if spec == 'misspecified_exposure':
        exposure_design = Columns([0, 2])                       # A ~ LO+LM2
    elif scenario == 'I':
        exposure_design = Columns([0, 1, 2])                    # A ~ LO+LM1+LM2
    else:
        exposure_design = Columns([0, 1, 2], products=[(0, 1)])  # A ~ LO+LM1+LM2+LO*LM1
    if scenario == 'II' and spec == 'misspecified_exposure':
        exposure_observed_design = Columns([0, 2])                      # RA ~ LO+LM2
    else:
        exposure_observed_design = Saturated()                          # RA ~ LO*LM1*LM2 (unused in I)
    outcome = OUTCOME['misspecified' if spec == 'misspecified_outcome' else 'full']
    return {
        'exposure': DesignLogisticClassifier(exposure_design),
        'exposure_observed': DesignLogisticClassifier(exposure_observed_design),
        # R(L)~LO; RL1~LO and RL2~LO+LM1+LO*LM1 (Scenario III): saturated in each stage.
        'confounder_observed': DesignLogisticClassifier(Saturated()),
        'outcome': DesignGLMRegressor(outcome),
        # pred1 ~ LO;  pred1 ~ LO+LM1+LO*LM1, pred0 ~ LO (III): saturated.
        'backward': DesignGLMRegressor(Saturated(intercept_col=0)),
    }


def arrays(frame, scenario):
    """Package inputs from one exported dataset, after their own preprocessing.

    Keyword arguments:
    frame -- one dataset's rows with columns Y, A, LO, LM1, LM2 (NaN where
        missing).
    scenario -- 'I', 'II' or 'III'; in III, LM2 is set to NaN wherever LM1
        is missing, as their scripts do.

    Returns:
    (Y, A, observed_confounders, missing_confounders): (n,), (n,), (n, 1) and (n, 2) float arrays,
    missing_confounders columns [LM1, LM2].
    """
    missing_confounder_1 = frame['LM1'].to_numpy(float)
    missing_confounder_2 = frame['LM2'].to_numpy(float)
    if scenario == 'III':
        # Their MNAR3 scripts: tmpdata$LM2 = ifelse(is.na(tmpdata$LM1), NA, tmpdata$LM2)
        missing_confounder_2 = np.where(np.isnan(missing_confounder_1), np.nan,
                                        missing_confounder_2)
    return (frame['Y'].to_numpy(float), frame['A'].to_numpy(float),
            frame[['LO']].to_numpy(float),
            np.column_stack((missing_confounder_1, missing_confounder_2)))


def estimate(args):
    """Fit the package's TMLE-A (I, II) or TMLE-B (III) for every spec on one dataset.

    Keyword arguments:
    args -- tuple (scenario, rep, frame): scenario name, rep number and the
        dataset's rows (one argument, for ProcessPoolExecutor.map).

    Returns:
    list of dicts, one per spec, with scenario, method ('TMLE'), spec, rep,
    estimate, if_se and error ('' on success; estimate and if_se NaN on
    failure).
    """
    scenario, rep, frame = args
    outcome, exposure, observed_confounders, missing_confounders = arrays(frame, scenario)
    fit = TMLEB if scenario == 'III' else TMLEA
    rows = []
    for spec in SPECS:
        models = their_models(scenario, spec)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                out = fit(outcome, exposure, observed_confounders, missing_confounders, 1,
                          estimators=dict({k: models[k] for k in ('exposure', 'exposure_observed',
                                                                  'confounder_observed')},
                                          outcome=models['outcome'], backward=models['backward']),
                          return_inference=True)
                est, se, err = float(out['estimates'][0]), float(out['se'][0]), ''
            except Exception as exc:  # record and continue
                est, se, err = np.nan, np.nan, f'{type(exc).__name__}: {exc}'
        rows.append(dict(scenario=scenario, method='TMLE', spec=spec, rep=rep,
                         estimate=est, if_se=se, error=err))
    return rows


def main(argv=None):
    """Run every exported dataset (rep <= --reps) and write results/package_estimates.csv.

    argv is a list of command-line arguments (default sys.argv): --reps
    (default 1000) and --jobs (default 10).
    """
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--reps', type=int, default=1000)
    parser.add_argument('--jobs', type=int, default=10)
    args = parser.parse_args(argv)
    tasks = []
    for scenario in ('I', 'II', 'III'):
        data = pd.read_csv(HERE / 'data' / f'scenario_{scenario}.csv')
        data = data[data['rep'] <= args.reps]
        tasks += [(scenario, int(rep), frame) for rep, frame in data.groupby('rep')]
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for result in tqdm(pool.map(estimate, tasks, chunksize=8), total=len(tasks),
                           desc='datasets', unit='dataset'):
            rows += result
    out = HERE / 'results' / 'package_estimates.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
