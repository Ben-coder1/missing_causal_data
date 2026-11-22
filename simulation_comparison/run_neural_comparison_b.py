"""Matched TMLE-B pilot with neural probability models and optional neural outcomes."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import warnings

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
from run_comparison_b import (
    TMLEB, RESULTS, configure_models, summarize, TRUE_MEAN, max_targeting_error, source_hashes,
)
from link_function_suites import LOGISTIC_LINK_FUNCTION_SUITE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replications', type=int, default=100)
    args = parser.parse_args()
    if not 2 <= args.replications <= 1000:
        parser.error('Use between 2 and 1000 replications.')
    output = RESULTS / f'neural_{args.replications}'
    output.mkdir(parents=True, exist_ok=True)
    network = make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(16,), alpha=.1, max_iter=500,
        early_stopping=True, random_state=42,
    ))
    # A single pi_RL model specification is independently fitted at every stage.
    choices = {name: network for name in ('pi_A', 'pi_RA', 'pi_RL')}
    _, paper_suite = configure_models('correct')
    neural_suite = dict(LOGISTIC_LINK_FUNCTION_SUITE, regression=FractionalResponseNeuralNet())
    configs = {'neural_pi_logistic_outcomes': paper_suite, 'neural_pi_neural_outcomes': neural_suite}
    rows = []
    started = time.perf_counter()
    for replication in range(1, args.replications + 1):
        data = pd.read_csv(RESULTS / 'data' / f'rep_{replication:04d}.csv.gz')
        for configuration, suite in configs.items():
            fit_started = time.perf_counter()
            with warnings.catch_warnings(record=True) as emitted:
                warnings.simplefilter('always')
                try:
                    result = TMLEB(
                        data.Y.to_numpy(), data.A.to_numpy(), data[['LO']].to_numpy(),
                        data[['LM1', 'LM2']].to_numpy(), [1], estimators=choices,
                        link_function_suite=suite, return_intermediates=True,
                    )
                    estimate, residual, error = result['estimates'][0], max_targeting_error(result), ''
                    if not np.isfinite(estimate):
                        raise ValueError('The final estimate is nonfinite.')
                except Exception as exception:
                    estimate, residual, error = np.nan, np.nan, repr(exception)
            rows.append({'configuration': configuration, 'replication': replication,
                         'estimate': estimate, 'max_targeting_error': residual, 'error': error,
                         'seconds': time.perf_counter() - fit_started,
                         'warning_count': len(emitted),
                         'warnings': ' | '.join(str(w.message) for w in emitted)})
        if replication % 10 == 0 or replication == args.replications:
            pd.DataFrame(rows).to_csv(output / 'estimates.csv', index=False)
            print(f'Neural TMLE-B: {replication}/{args.replications}; '
                  f'{time.perf_counter() - started:.1f} seconds', flush=True)
    fits = pd.DataFrame(rows)
    baseline = pd.read_csv(RESULTS / 'python_estimates.csv')
    baseline = baseline[(baseline.scenario == 'correct') & (baseline.replication <= args.replications)]
    if len(baseline) != args.replications or baseline.replication.nunique() != args.replications:
        raise ValueError('Run the matched parametric baseline first.')
    baseline = baseline.rename(columns={'python_estimate': 'estimate'})
    baseline['configuration'] = 'original_logistic'
    all_fits = pd.concat([baseline, fits], ignore_index=True)
    all_fits.to_csv(output / 'matched_estimates.csv', index=False)
    summary = []
    for configuration, part in all_fits.groupby('configuration'):
        values = part.estimate.dropna().to_numpy()
        if len(values) < 2:
            raise RuntimeError(f'Insufficient successful fits for {configuration}.')
        metrics = summarize(values)
        summary.append({'configuration': configuration, 'requested': args.replications,
                        'successful': len(values), 'failures': args.replications - len(values),
                        **metrics, 'bias_x100': 100 * metrics['bias'],
                        'empirical_se_x100': 100 * metrics['empirical_se'],
                        'rmse_x100': 100 * metrics['rmse'],
                        'bias_mcse_x100': 100 * metrics['bias_mcse'],
                        'warnings': int(part.warning_count.sum()),
                        'max_targeting_error': float(part.max_targeting_error.max()),
                        'mean_fit_seconds': float(part.seconds.mean())})
    summary = pd.DataFrame(summary)
    summary.to_csv(output / 'summary.csv', index=False)
    metadata = {'replications': args.replications, 'sample_size': 2500,
                'target_exposure': [1], 'truth': TRUE_MEAN,
                'probability_network': network.named_steps['mlpclassifier'].get_params(),
                'outcome_network': FractionalResponseNeuralNet().get_params(),
                'logistic_outcomes': 'Authors\' initial interactions and both backward regressions',
                'link': 'logit/expit', 'targeting': 'unchanged numerical epsilon solver',
                'cross_fitting': False, 'bootstrap_coverage': False,
                'elapsed_seconds': time.perf_counter() - started, 'source_sha256': source_hashes()}
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(summary[['configuration', 'successful', 'failures', 'bias_x100',
                   'empirical_se_x100', 'rmse_x100', 'bias_mcse_x100', 'warnings']].to_string(index=False))
    if all_fits.estimate.isna().any():
        raise RuntimeError('Failed fits are recorded; summaries use successful fits only.')


if __name__ == '__main__':
    main()
