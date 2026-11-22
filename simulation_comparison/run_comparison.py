"""Compare our TMLEA against R on the exact same R-generated datasets."""

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

# These are small GLMs; avoid nested BLAS threading overhead by default.
for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(variable, '1')

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python_package' / 'src'))
from model_dictionaries import ESTIMATORS
from link_function_suites import LOGISTIC_LINK_FUNCTION_SUITE
from paper_models import (
    PaperProbabilityRegression, fit_paper_outcome, fit_misspecified_outcome,
)

TMLEA = runpy.run_path(str(ROOT / 'python_package' / 'src' / 'TMLE-A.py'))['TMLEA']
TRUE_MEAN = 0.2875733  # Authors' sim_analysis.R benchmark.
# Table 3, Scenario II: bias and empirical SE, both multiplied by 100.
PAPER = {
    'correct': (0.06, 1.87),
    'misspecified_outcome': (0.04, 1.87),
    'misspecified_probabilities': (0.06, 1.84),
}


def configure_models(scenario):
    ESTIMATORS['paper_A'] = lambda: PaperProbabilityRegression('A')
    ESTIMATORS['paper_RA'] = lambda: PaperProbabilityRegression('RA')
    ESTIMATORS['paper_RL'] = lambda: PaperProbabilityRegression('RL')
    ESTIMATORS['paper_misspecified'] = lambda: PaperProbabilityRegression('misspecified')
    choices = {'pi_A': 'paper_A', 'pi_RA': 'paper_RA', 'pi_RL': 'paper_RL'}
    suite = LOGISTIC_LINK_FUNCTION_SUITE.copy()
    suite['estimate_eta_1'] = fit_paper_outcome
    if scenario == 'misspecified_outcome':
        suite['estimate_eta_1'] = fit_misspecified_outcome
    if scenario == 'misspecified_probabilities':
        choices.update(pi_A='paper_misspecified', pi_RA='paper_misspecified')
    return choices, suite


def summarize(values):
    bias = values.mean() - TRUE_MEAN
    empirical_se = values.std(ddof=1)
    return {
        'mean': values.mean(), 'bias': bias, 'empirical_se': empirical_se,
        'rmse': np.sqrt(np.mean((values - TRUE_MEAN) ** 2)),
        'mse_as_in_R': bias ** 2 + empirical_se ** 2,
        'bias_mcse': empirical_se / np.sqrt(len(values)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replications', type=int, default=1000)
    parser.add_argument('--fit-only', action='store_true', help='Save Python estimates before R finishes.')
    parser.add_argument('--reuse-python-estimates', action='store_true', help='Summarize an existing Python run.')
    args = parser.parse_args()
    results = ROOT / 'simulation_comparison' / 'results'
    if args.replications < 2:
        parser.error('Use at least two replications.')
    configs = {scenario: configure_models(scenario) for scenario in PAPER}
    rows = []
    # Read each R-generated dataset once and reuse it across specifications.
    replications = [] if args.reuse_python_estimates else range(1, args.replications + 1)
    for replication in replications:
        data = pd.read_csv(results / 'data' / f'rep_{replication:04d}.csv.gz')
        for scenario, (choices, suite) in configs.items():
            try:
                estimate = TMLEA(
                    Y=data.Y.to_numpy(), A=data.A.to_numpy(),
                    L_O=data[['LO']].to_numpy(), L_M=data[['LM1', 'LM2']].to_numpy(),
                    a=np.array([1]), estimators=choices, link_function_suite=suite,
                )[0]
                rows.append({'scenario': scenario, 'replication': replication,
                             'python_estimate': estimate, 'error': ''})
            except Exception as error:
                rows.append({'scenario': scenario, 'replication': replication,
                             'python_estimate': np.nan, 'error': repr(error)})
        if replication % 100 == 0:
            print(f'Python: {replication} datasets completed', flush=True)
    python_file = results / 'python_estimates.csv'
    if not args.reuse_python_estimates:
        pd.DataFrame(rows).to_csv(python_file, index=False)
    if args.fit_only:
        return
    python_estimates = pd.read_csv(python_file)
    python_estimates = python_estimates[python_estimates.replication <= args.replications]
    references = pd.read_csv(results / 'r_estimates.csv')
    references = references[references.replication <= args.replications]
    for table in (references, python_estimates):
        if any((table.scenario == s).sum() != args.replications for s in PAPER):
            parser.error('Generate sufficient R and Python replications for all three scenarios first.')
    paired = references.merge(python_estimates, on=['scenario', 'replication'],
                              validate='one_to_one')
    paired['difference'] = paired.python_estimate - paired.r_estimate
    paired.to_csv(results / 'paired_estimates.csv', index=False)
    summary = []
    agreement = {}
    for scenario, (paper_bias, paper_se) in PAPER.items():
        part = paired[paired.scenario == scenario]
        successful = part.python_estimate.notna()
        agreement[scenario] = {
            'failures': int((~successful).sum()),
            'max_absolute_difference': float(part.difference.abs().max()),
            'mean_absolute_difference': float(part.difference.abs().mean()),
        }
        for name, column in [('R', 'r_estimate'), ('Python', 'python_estimate')]:
            values = part.loc[successful, column].to_numpy()
            if not len(values):
                raise RuntimeError(f'No successful fits for {scenario}; see paired_estimates.csv')
            metrics = summarize(values)
            summary.append({'scenario': scenario, 'implementation': name,
                            'replications': len(values), **metrics,
                            'bias_x100': 100 * metrics['bias'],
                            'empirical_se_x100': 100 * metrics['empirical_se'],
                            'paper_bias_x100': paper_bias, 'paper_se_x100': paper_se})
    summary = pd.DataFrame(summary)
    summary.to_csv(results / 'summary.csv', index=False)
    (results / 'agreement.json').write_text(json.dumps(agreement, indent=2))
    import scipy
    import statsmodels
    import sklearn
    metadata = {'replications': args.replications, 'sample_size': 2500,
                'target_exposure': [1], 'truth_used': TRUE_MEAN,
                'numpy': np.__version__, 'scipy': scipy.__version__,
                'statsmodels': statsmodels.__version__, 'sklearn': sklearn.__version__,
                'r_backend': (results / 'r_backend.txt').read_text()}
    (results / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(summary[['scenario', 'implementation', 'replications', 'bias_x100',
                   'empirical_se_x100', 'paper_bias_x100', 'paper_se_x100']].to_string(index=False))
    print(json.dumps(agreement, indent=2))
    if paired.python_estimate.isna().any():
        raise RuntimeError('Some fits failed; see paired_estimates.csv. Failures are not silently discarded.')


if __name__ == '__main__':
    main()
