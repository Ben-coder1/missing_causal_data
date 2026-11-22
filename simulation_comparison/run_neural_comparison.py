"""Pilot neural-nuisance comparison on the saved original R datasets.

Both configurations retain the logit/expit link and numerical targeting.
Only the nuisance regression choices change. Defaults to 100 matched datasets.
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(name, '1')

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'examples'))
from neural_regression import FractionalResponseNeuralNet
from run_comparison import TMLEA, configure_models, summarize, TRUE_MEAN
from link_function_suites import LOGISTIC_LINK_FUNCTION_SUITE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replications', type=int, default=100)
    args = parser.parse_args()
    if not 2 <= args.replications <= 1000:
        parser.error('Use between 2 and 1000 saved replications.')
    folder = ROOT / 'simulation_comparison' / 'results'
    output = folder / f'neural_{args.replications}'
    output.mkdir(exist_ok=True)

    probability_network = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(16,), alpha=.1, max_iter=500,
                      early_stopping=True, random_state=42),
    )
    estimators = {name: probability_network for name in ('pi_A', 'pi_RA', 'pi_RL')}
    _, logistic_suite = configure_models('correct')  # Authors' outcome interactions.
    neural_suite = LOGISTIC_LINK_FUNCTION_SUITE.copy()
    neural_suite['regression'] = FractionalResponseNeuralNet()
    suites = {'neural_pi_logistic_outcomes': logistic_suite,
              'neural_pi_neural_outcomes': neural_suite}
    rows = []
    started = time.perf_counter()
    for replication in range(1, args.replications + 1):
        data = pd.read_csv(folder / 'data' / f'rep_{replication:04d}.csv.gz')
        for configuration, suite in suites.items():
            fit_started = time.perf_counter()
            with warnings.catch_warnings(record=True) as emitted:
                warnings.simplefilter('always')
                try:
                    result = TMLEA(
                        data.Y.to_numpy(), data.A.to_numpy(), data[['LO']].to_numpy(),
                        data[['LM1', 'LM2']].to_numpy(), [1], estimators=estimators,
                        link_function_suite=suite, return_intermediates=True,
                    )
                    estimate = result['estimates'][0]
                    error = ''
                    max_residual = max(item['weighted_mean_error']
                                       for stage in result['targeting_diagnostics'].values()
                                       for item in stage)
                except Exception as exception:
                    estimate, max_residual = np.nan, np.nan
                    error = repr(exception)
            rows.append({'configuration': configuration, 'replication': replication,
                         'estimate': estimate, 'error': error,
                         'seconds': time.perf_counter() - fit_started,
                         'max_targeting_error': max_residual,
                         'warning_count': len(emitted),
                         'warnings': ' | '.join(str(w.message) for w in emitted)})
        if replication % 10 == 0 or replication == args.replications:
            pd.DataFrame(rows).to_csv(output / 'estimates.csv', index=False)
            print(f'{replication}/{args.replications} datasets; '
                  f'{time.perf_counter() - started:.1f} seconds', flush=True)

    fits = pd.DataFrame(rows)
    baseline = pd.read_csv(folder / 'python_estimates.csv')
    baseline = baseline[(baseline.scenario == 'correct')
                        & (baseline.replication <= args.replications)]
    if len(baseline) != args.replications:
        raise ValueError('The original logistic reference must contain all requested replications.')
    baseline = baseline[['replication', 'python_estimate']].rename(columns={'python_estimate': 'estimate'})
    baseline['configuration'] = 'original_logistic'
    all_fits = pd.concat([baseline, fits], ignore_index=True)
    all_fits.to_csv(output / 'matched_estimates.csv', index=False)
    summary = []
    for configuration, part in all_fits.groupby('configuration'):
        successful = part.estimate.notna()
        values = part.loc[successful, 'estimate'].to_numpy()
        metrics = summarize(values)
        summary.append({'configuration': configuration, 'requested': args.replications,
                        'successful': int(successful.sum()), 'failures': int((~successful).sum()),
                        **metrics, 'bias_x100': 100 * metrics['bias'],
                        'empirical_se_x100': 100 * metrics['empirical_se'],
                        'rmse_x100': 100 * metrics['rmse'],
                        'bias_mcse_x100': 100 * metrics['bias_mcse'],
                        'warnings': int(part.warning_count.fillna(0).sum()),
                        'mean_fit_seconds': part.seconds.mean()})
    summary = pd.DataFrame(summary)
    summary.to_csv(output / 'summary.csv', index=False)
    metadata = {'replications': args.replications, 'sample_size': 2500,
                'target_exposure': [1], 'truth': TRUE_MEAN,
                'probability_network': probability_network.get_params()['mlpclassifier'].get_params(),
                'outcome_network': FractionalResponseNeuralNet().get_params(),
                'logistic_outcomes': 'Original paper interactions via fit_paper_outcome; eta_0 logistic',
                'link': 'logit/expit', 'targeting': 'unchanged Brent numerical root solver',
                'cross_fitting': False, 'bootstrap_coverage': False,
                'elapsed_seconds': time.perf_counter() - started}
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(summary[['configuration', 'successful', 'failures', 'bias_x100',
                   'empirical_se_x100', 'rmse_x100', 'bias_mcse_x100', 'warnings']].to_string(index=False))
    if fits.estimate.isna().any():
        raise RuntimeError('Failed fits are recorded in estimates.csv; summaries use successful fits only.')


if __name__ == '__main__':
    main()
