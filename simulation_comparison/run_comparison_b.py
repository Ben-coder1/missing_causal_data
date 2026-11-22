"""Compare TMLE-B with the original R scripts on their exact saved datasets."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(name, '1')

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python_package' / 'src'))
from paper_models_b import configure_models
from run_comparison import summarize, TRUE_MEAN

TMLEB = runpy.run_path(str(ROOT / 'python_package' / 'src' / 'TMLE-B.py'))['TMLEB']
RESULTS = ROOT / 'simulation_comparison' / 'results' / 'tmle_b'
PAPER = {'correct': (.03, 2.09), 'misspecified_outcome': (.01, 2.10),
         'misspecified_exposure': (.03, 2.10)}


def max_targeting_error(result):
    diagnostics = result['targeting_diagnostics']
    items = list(diagnostics['step_3'])
    items.extend(item for stage in diagnostics['step_4'].values() for item in stage)
    return max(item['weighted_mean_error'] for item in items)


def source_hashes():
    files = [ROOT / 'python_package' / 'src' / name for name in
             ('TMLE-B.py', 'probability_helpers.py', 'outcome_helpers.py',
              'model_dictionaries.py', 'link_function_suites.py')]
    files.extend(ROOT / 'simulation_comparison' / name for name in
                 ('paper_models.py', 'paper_models_b.py', 'export_data_b.R', 'run_reference_b.R',
                  'run_comparison_b.py', 'run_neural_comparison_b.py'))
    files.extend(ROOT / 'MNAR3_monotone_simulation_tudy' / name for name in
                 ('datagen.R', 'tmle.R', 'misspecify/tmle_mis_out.R', 'misspecify/tmle_mis_ipw.R'))
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files if path.exists()}


def fit_replication(replication):
    data = pd.read_csv(RESULTS / 'data' / f'rep_{replication:04d}.csv.gz')
    rows = []
    for scenario in PAPER:
        choices, suite = configure_models(scenario)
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
        rows.append({'scenario': scenario, 'replication': replication,
                     'python_estimate': estimate, 'error': error,
                     'max_targeting_error': residual, 'seconds': time.perf_counter() - fit_started,
                     'warning_count': len(emitted),
                     'warnings': ' | '.join(str(w.message) for w in emitted)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replications', type=int, default=1000)
    parser.add_argument('--fit-only', action='store_true')
    parser.add_argument('--reuse-python-estimates', action='store_true')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if not 2 <= args.replications <= 1000:
        parser.error('Use between 2 and 1000 original replications.')
    if args.workers < 1:
        parser.error('workers must be positive.')
    RESULTS.mkdir(parents=True, exist_ok=True)
    python_file = RESULTS / 'python_estimates.csv'
    rows = []
    started = time.perf_counter()
    if not args.reuse_python_estimates:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = pool.map(fit_replication, range(1, args.replications + 1))
            for replication, batch in enumerate(results, 1):
                rows.extend(batch)
                if replication % 100 == 0 or replication == args.replications:
                    pd.DataFrame(rows).to_csv(python_file, index=False)
                    print(f'Python: {replication}/{args.replications}; '
                          f'{time.perf_counter() - started:.1f} seconds', flush=True)
        (RESULTS / 'python_fit_metadata.json').write_text(json.dumps({
            'replications': args.replications, 'elapsed_seconds': time.perf_counter() - started,
            'workers': args.workers,
            'source_sha256': source_hashes(),
        }, indent=2))
    if args.fit_only:
        return
    python = pd.read_csv(python_file)
    reference = pd.read_csv(RESULTS / 'r_estimates.csv')
    python = python[python.replication <= args.replications]
    reference = reference[reference.replication <= args.replications]
    for table in (python, reference):
        for scenario in PAPER:
            ids = table.loc[table.scenario == scenario, 'replication']
            if len(ids) != args.replications or set(ids) != set(range(1, args.replications + 1)):
                raise ValueError(f'Missing or duplicate replications for {scenario}.')
    paired = reference.merge(python, on=['scenario', 'replication'], validate='one_to_one')
    paired['difference'] = paired.python_estimate - paired.r_estimate
    paired.to_csv(RESULTS / 'paired_estimates.csv', index=False)
    summary, agreement = [], {}
    for scenario, (paper_bias, paper_se) in PAPER.items():
        part = paired[paired.scenario == scenario]
        agreement[scenario] = {
            'python_failures': int(part.python_estimate.isna().sum()),
            'r_failures': int(part.r_estimate.isna().sum()),
            'max_absolute_difference': float(part.difference.abs().max()),
            'mean_absolute_difference': float(part.difference.abs().mean()),
            'max_targeting_error': float(part.max_targeting_error.max()),
            'warnings': int(part.warning_count.sum()),
        }
        for implementation, column in [('R', 'r_estimate'), ('Python', 'python_estimate')]:
            values = part[column].dropna().to_numpy()
            if len(values) < 2:
                raise RuntimeError(f'Insufficient successful {implementation} fits for {scenario}.')
            metrics = summarize(values)
            summary.append({'scenario': scenario, 'implementation': implementation,
                            'requested': args.replications, 'successful': len(values),
                            'failures': args.replications - len(values), **metrics,
                            'bias_x100': 100 * metrics['bias'],
                            'empirical_se_x100': 100 * metrics['empirical_se'],
                            'standardized_bias_x100': 100 * metrics['bias'] / metrics['empirical_se'],
                            'mse_x100': 100 * metrics['mse_as_in_R'],
                            'paper_bias_x100': paper_bias, 'paper_se_x100': paper_se})
    summary = pd.DataFrame(summary)
    summary.to_csv(RESULTS / 'summary.csv', index=False)
    (RESULTS / 'agreement.json').write_text(json.dumps(agreement, indent=2))
    # Independently check our summaries against the same calculations in R.
    r_analysis = pd.read_csv(RESULTS / 'r_analysis.csv').set_index('scenario').loc[list(PAPER)]
    r_summary = summary[summary.implementation == 'R'].set_index('scenario').loc[list(PAPER)]
    metrics = ['mean', 'bias_x100', 'empirical_se_x100', 'standardized_bias_x100', 'mse_x100']
    summary_error = float(np.max(np.abs(r_analysis[metrics].to_numpy() - r_summary[metrics].to_numpy())))
    if summary_error > 1e-10:
        raise RuntimeError('Python summary calculations disagree with the R analysis.')
    manifest = json.loads((RESULTS / 'data_integrity.json').read_text())
    requested_files = [f'rep_{replication:04d}.csv.gz' for replication in range(1, args.replications + 1)]
    data_unchanged = all(
        name in manifest['sha256']
        and hashlib.sha256((RESULTS / 'data' / name).read_bytes()).hexdigest() == manifest['sha256'][name]
        for name in requested_files
    )
    if not data_unchanged:
        raise RuntimeError('The saved input cache changed or does not match the requested replications.')
    python_summary = summary[summary.implementation == 'Python'].set_index('scenario')
    paper_matches = {
        scenario: {'bias': f"{python_summary.loc[scenario, 'bias_x100']:.2f}" == f'{bias:.2f}',
                   'se': f"{python_summary.loc[scenario, 'empirical_se_x100']:.2f}" == f'{se:.2f}'}
        for scenario, (bias, se) in PAPER.items()
    }
    checks = {'r_summary_max_absolute_difference': summary_error,
              'input_datasets_unchanged': data_unchanged,
              'validated_input_datasets': args.replications,
              'paper_rounded_matches': paper_matches}
    (RESULTS / 'analysis_checks.json').write_text(json.dumps(checks, indent=2))
    import scipy
    import sklearn
    import statsmodels
    metadata = {'replications': args.replications, 'sample_size': 2500,
                'target_exposure': [1], 'truth': TRUE_MEAN,
                'paper_comparison': 'Table 3, Scenario III, TMLE-B; bias and SE multiplied by 100',
                'numpy': np.__version__, 'scipy': scipy.__version__,
                'sklearn': sklearn.__version__, 'statsmodels': statsmodels.__version__,
                'r_backend': (RESULTS / 'r_backend.txt').read_text(),
                'cross_fitting': False, 'bootstrap_coverage': False,
                'source_sha256': source_hashes()}
    (RESULTS / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(summary[['scenario', 'implementation', 'successful', 'failures', 'bias_x100',
                   'empirical_se_x100', 'paper_bias_x100', 'paper_se_x100']].to_string(index=False))
    print(json.dumps(agreement, indent=2))
    if paired[['python_estimate', 'r_estimate']].isna().any().any():
        raise RuntimeError('Fit failures are recorded in paired_estimates.csv.')
    if paired.difference.abs().max() > 1e-6:
        raise RuntimeError('Python/R discrepancy exceeds 1e-6; inspect paired_estimates.csv.')


if __name__ == '__main__':
    main()
