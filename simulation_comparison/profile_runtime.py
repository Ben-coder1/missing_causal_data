"""Profile complete Python TMLE fits and benchmark scaling on Python data."""

import argparse
import cProfile
import hashlib
import gzip
import json
import os
from pathlib import Path
import platform
import pstats
import runpy
import sys
import time
import warnings

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(variable, '1')

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python_package' / 'src'))
sys.path.insert(0, str(ROOT / 'examples'))
from link_function_suites import LOGISTIC_LINK_FUNCTION_SUITE
from neural_regression import FractionalResponseNeuralNet
from python_datagen import generate_tmle_data
from runtime_flamegraph import WallTimeStacks, write_flamegraph_html

ALGORITHMS = {name: runpy.run_path(str(ROOT / 'python_package' / 'src' / filename))[name]
              for name, filename in [('TMLEA', 'TMLE-A.py'), ('TMLEB', 'TMLE-B.py')]}
MODES = ('logistic', 'neural_pi', 'neural_all')


def model_configuration(mode):
    suite = LOGISTIC_LINK_FUNCTION_SUITE.copy()
    if mode == 'logistic':
        return None, suite
    network = make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(16,), alpha=.1, max_iter=500,
        early_stopping=True, random_state=42,
    ))
    choices = {name: network for name in ('pi_A', 'pi_RA', 'pi_RL')}
    if mode == 'neural_all':
        suite['regression'] = FractionalResponseNeuralNet()
    elif mode != 'neural_pi':
        raise ValueError(mode)
    return choices, suite


def dataset_hash(data):
    digest = hashlib.sha256()
    for name, values in data.items():
        digest.update(name.encode())
        digest.update(str(values.shape).encode())
        digest.update(np.asarray(values).tobytes())
    return digest.hexdigest()


def timed_fit(algorithm, mode, data):
    choices, suite = model_configuration(mode)
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter('always')
        started = time.perf_counter_ns()
        try:
            estimates = ALGORITHMS[algorithm](**data, estimators=choices, link_function_suite=suite)
            elapsed = (time.perf_counter_ns() - started) / 1e9
            if estimates.shape != data['a'].shape or not np.isfinite(estimates).all():
                raise ValueError('Invalid estimate shape or nonfinite estimates.')
            error = ''
        except Exception as exception:
            elapsed = (time.perf_counter_ns() - started) / 1e9
            error = repr(exception)
    return {'seconds': elapsed, 'error': error, 'warning_count': len(emitted),
            'warnings': ' | '.join(str(item.message) for item in emitted)}


def summarize_timings(rows):
    records = []
    group_columns = ['n', 'n_l_o', 'n_l_m', 'n_a_levels', 'algorithm', 'mode']
    for group, part in rows.groupby(group_columns, sort=True):
        successful = part.error.fillna('') == ''
        values = part.loc[successful, 'seconds']
        records.append(dict(zip(group_columns, group)) | {
            'requested': len(part), 'successful': int(successful.sum()),
            'failures': int((~successful).sum()), 'median_seconds': values.median(),
            'q25_seconds': values.quantile(.25), 'q75_seconds': values.quantile(.75),
            'min_seconds': values.min(), 'max_seconds': values.max(),
            'mean_seconds': values.mean(), 'warning_count': int(part.warning_count.sum()),
        })
    return pd.DataFrame(records)


def collect_profiles(data, folder):
    profiles, functions, raw_stats = [], [], []
    profile_folder = folder / 'profiles'
    profile_folder.mkdir(exist_ok=True)
    for algorithm, function in ALGORITHMS.items():
        for mode in MODES:
            choices, suite = model_configuration(mode)
            label = f'{algorithm} / {mode}'
            collector = WallTimeStacks(label)
            with warnings.catch_warnings(record=True) as emitted:
                warnings.simplefilter('always')
                collector.run(function, **data, estimators=choices, link_function_suite=suite)
            profile = collector.export()
            if not profile['balanced'] or profile['attributed_seconds'] <= 0:
                raise RuntimeError(f'Invalid call-stack accounting for {label}.')
            profile['algorithm'], profile['mode'] = algorithm, mode
            profile['warning_count'] = len(emitted)
            profiles.append(profile)
            functions.extend({'algorithm': algorithm, 'mode': mode, **row} for row in profile['functions'])
            collapsed = '\n'.join(';'.join(item['stack']) + f" {item['self_seconds']:.9f}"
                                  for item in profile['collapsed'])
            with gzip.open(profile_folder / f'{algorithm}_{mode}.folded.gz', 'wt', encoding='utf-8') as stream:
                stream.write(collapsed)
            # A separate standard-library profile is useful in pstats/SnakeViz.
            choices, suite = model_configuration(mode)
            profiler = cProfile.Profile()
            profiler.runcall(function, **data, estimators=choices, link_function_suite=suite)
            profiler.dump_stats(str(profile_folder / f'{algorithm}_{mode}.prof'))
            for (filename, line, name), (primitive, calls, own, cumulative, _) in pstats.Stats(profiler).stats.items():
                raw_stats.append({'algorithm': algorithm, 'mode': mode, 'file': filename,
                                  'line': line, 'function': name, 'primitive_calls': primitive,
                                  'calls': calls, 'self_seconds': own, 'cumulative_seconds': cumulative})
            print(f'Profile complete: {label}', flush=True)
    with gzip.open(folder / 'flamegraphs.json.gz', 'wt', encoding='utf-8') as stream:
        json.dump(profiles, stream)
    pd.DataFrame(functions).to_csv(folder / 'profile_functions.csv', index=False)
    pd.DataFrame(raw_stats).to_csv(folder / 'cprofile_functions.csv', index=False)
    write_flamegraph_html(profiles, folder / 'flamegraphs.html')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=2500)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--seed', type=int, default=20261122)
    parser.add_argument('--l-m-grid', type=int, nargs='+', default=[1, 2, 4, 8])
    parser.add_argument('--l-o-grid', type=int, nargs='+', default=[1, 2, 5, 10, 20])
    parser.add_argument('--a-grid', type=int, nargs='+', default=[2, 3, 5, 8])
    parser.add_argument('--baseline-l-m', type=int, default=2)
    parser.add_argument('--baseline-l-o', type=int, default=2)
    parser.add_argument('--baseline-a', type=int, default=2)
    parser.add_argument('--output', type=Path, default=ROOT / 'simulation_comparison' / 'results' / 'runtime_benchmark')
    parser.add_argument('--skip-profiles', action='store_true')
    args = parser.parse_args()
    if args.n < 100 or args.repeats < 2:
        parser.error('Use n >= 100 and at least two timing repeats.')
    if min(args.l_m_grid + args.l_o_grid + [args.baseline_l_m, args.baseline_l_o]) < 1:
        parser.error('Use at least one observed and one partially observed confounder.')
    if min(args.a_grid + [args.baseline_a]) < 2:
        parser.error('Use at least two exposure levels.')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    baseline = (args.baseline_l_o, args.baseline_l_m, args.baseline_a)
    conditions = {baseline}
    conditions.update((args.baseline_l_o, q, args.baseline_a) for q in args.l_m_grid)
    conditions.update((p, args.baseline_l_m, args.baseline_a) for p in args.l_o_grid)
    conditions.update((args.baseline_l_o, args.baseline_l_m, a) for a in args.a_grid)
    conditions = [baseline] + sorted(conditions - {baseline})
    datasets, fingerprints, dimensions = {}, {}, []
    for p, q, a in conditions:
        seed = args.seed + 1009 * p + 9176 * q + 50021 * a
        data = generate_tmle_data(args.n, p, q, a, seed=seed)
        datasets[p, q, a] = data
        fingerprints[f'{p},{q},{a}'] = dataset_hash(data)
        dimensions.append({'n_l_o': p, 'n_l_m': q, 'n_a_levels': a, 'seed': seed,
                           'complete_confounders': int(np.isfinite(data['L_M']).all(axis=1).sum()),
                           'complete_cases': int((np.isfinite(data['L_M']).all(axis=1) & np.isfinite(data['A'])).sum())})
    rows = []
    jobs = [(algorithm, mode) for algorithm in ALGORITHMS for mode in MODES]
    started = time.perf_counter()
    with threadpool_limits(limits=1):
        # Warm imports/native libraries with one complete baseline fit per configuration.
        for algorithm, mode in jobs:
            warmup = timed_fit(algorithm, mode, datasets[baseline])
            if warmup['error']:
                raise RuntimeError(f'Warmup failed for {algorithm}/{mode}: {warmup["error"]}')
        pools = threadpool_info()
        for condition in conditions:
            p, q, a = condition
            data = datasets[condition]
            for repetition in range(args.repeats):
                offset = repetition % len(jobs)
                for algorithm, mode in jobs[offset:] + jobs[:offset]:
                    fit = timed_fit(algorithm, mode, data)
                    rows.append({'n': args.n, 'n_l_o': p, 'n_l_m': q, 'n_a_levels': a,
                                 'targets': len(data['a']), 'algorithm': algorithm, 'mode': mode,
                                 'repetition': repetition + 1, **fit})
            pd.DataFrame(rows).to_csv(output / 'timings.csv', index=False)
            print(f'Timed L_O={p}, L_M={q}, exposure levels={a}; '
                  f'{len(rows)} fits, {time.perf_counter()-started:.1f} seconds elapsed', flush=True)
        for condition, data in datasets.items():
            if dataset_hash(data) != fingerprints[','.join(map(str, condition))]:
                raise RuntimeError('An estimator mutated the shared simulation data.')
        summary = summarize_timings(pd.DataFrame(rows))
        summary.to_csv(output / 'runtime_summary.csv', index=False)
        if not args.skip_profiles:
            collect_profiles(datasets[baseline], output)
    import scipy
    import sklearn
    import statsmodels
    source_paths = [Path(__file__), ROOT / 'simulation_comparison' / 'python_datagen.py',
                    ROOT / 'simulation_comparison' / 'runtime_flamegraph.py',
                    ROOT / 'examples' / 'neural_regression.py']
    source_paths.extend((ROOT / 'python_package' / 'src').glob('*.py'))
    metadata = {'sample_size': args.n, 'repeats': args.repeats, 'warmups_per_configuration': 1,
                'baseline': dict(zip(('n_l_o', 'n_l_m', 'n_a_levels'), baseline)),
                'l_m_grid': args.l_m_grid, 'l_o_grid': args.l_o_grid, 'a_grid': args.a_grid,
                'conditions': dimensions, 'dataset_sha256': fingerprints,
                'all_exposure_levels_targeted': True, 'thread_limit': 1, 'threadpools': pools,
                'fits_run_serially': True, 'data_generation_timed': False,
                'profiling_included_in_medians': False, 'profiles_generated': not args.skip_profiles,
                'confounders_observed_target': .7, 'exposure_observed_target': .85,
                'neural_probability_settings': model_configuration('neural_pi')[0]['pi_A'].named_steps['mlpclassifier'].get_params(),
                'neural_outcome_settings': FractionalResponseNeuralNet().get_params(),
                'elapsed_seconds': time.perf_counter() - started,
                'python': sys.version, 'platform': platform.platform(), 'processor': platform.processor(),
                'reported_logical_cpus': os.cpu_count(), 'numpy': np.__version__,
                'scipy': scipy.__version__, 'sklearn': sklearn.__version__, 'statsmodels': statsmodels.__version__,
                'source_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in source_paths}}
    (output / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(summary[(summary.n_l_o == baseline[0]) & (summary.n_l_m == baseline[1])
                  & (summary.n_a_levels == baseline[2])][
                      ['algorithm', 'mode', 'successful', 'failures', 'median_seconds']].to_string(index=False))
    if summary.failures.sum():
        raise RuntimeError('Failed fits are recorded in timings.csv; inspect before interpreting medians.')


if __name__ == '__main__':
    main()
