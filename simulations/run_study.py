"""Run a simulation study: scenarios x specs x methods x reps, optionally with bootstrap.

Run it through the Makefile (make paper-replication, make paper-replication-boot,
make families, ...).
By default a run has 1,000 datasets and no bootstrap (scale r1000_b0). Studies,
sample sizes and learner settings are set in Python, in config.py. Each run
folder is summarized when it finishes (summarize.py).

Each (scenario, rep) is one task: the dataset and its bootstrap resamples
are shared by every spec and method (common random numbers). Rows are
appended to results/<run>/raw.csv as tasks finish, so an interrupted run
resumes where it stopped when started again with the same arguments
(settings.json records them; a mismatch is refused).

CIs: with a bootstrap (boot > 0), Wald intervals from the bootstrap SE
(estimate +/- 1.96 SE_boot) and percentile intervals are stored for every
method. TMLE-A/B and CV-TMLE-A/B also store the influence-function SE
(if_se), which gives their only intervals in no-bootstrap runs (the
default). summarize.py reports coverage for each available interval.
"""

import argparse
import csv
import io
import json
import os
import pickle
import sys
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_variable, '1')

import numpy as np
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from config import (BASE_SEED, DEFAULT_N, ESTIMAND_A, MIN_BOOT_SUCCESS,  # noqa: E402
                    SCALES, STUDIES)
from dgp import PAPER_SCENARIOS, SCENARIOS  # noqa: E402
from methods import MethodNotAvailable, label, run_method  # noqa: E402
from nuisance import choose_models  # noqa: E402
from methods.mi import M_IMPUTATIONS, MAX_ITERATIONS  # noqa: E402
from nuisance.learners import LEARNERS, learner_name, learner_settings, uses_pi  # noqa: E402

FIELDS = ['study', 'scenario', 'spec', 'learner', 'method', 'label',
          'rep', 'n', 'estimate', 'boot_se', 'boot_lo', 'boot_hi', 'boot_ok',
          'boot_failed', 'boot_error', 'if_se', 'seconds_point', 'seconds_boot', 'error']

# Seed index per scenario. The paper's scenarios keep 0, 1, 2 (as before the
# D1-D4 families were added, so earlier results reproduce); other scenarios
# get a stable index from their name.
SCENARIO_INDEX = {name: i for i, name in enumerate(sorted(PAPER_SCENARIOS))}
SCENARIO_INDEX.update({name: 1000 + zlib.crc32(name.encode()) % 10 ** 6
                       for name in SCENARIOS if name not in SCENARIO_INDEX})


def _estimate(name, data, models, rng):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = run_method(name, data, models, ESTIMAND_A, rng)
    if not np.isfinite(result['estimate']):
        raise FloatingPointError('non-finite estimate')
    return result


def expected_combos(specs_names, method_names, learners):
    """(spec, method, learner) rows of one dataset. TMLE runs once per learner;
    other methods use the spec's models."""
    return [(specs_name, name, learner) for specs_name in specs_names for name in method_names
            for learner in (learners if uses_pi(name) else ['spec'])]


def _method_rngs(method_seq, name):
    """Point-estimate and bootstrap streams, fixed by the method's name (so
    the grid's order does not matter, and MI is paired across specs)."""
    seq = np.random.SeedSequence(method_seq.entropy,
                                 spawn_key=method_seq.spawn_key + (zlib.crc32(name.encode()),))
    return [np.random.default_rng(s) for s in seq.spawn(2)]


def run_task(job):
    """One (scenario, rep): all specs x methods, point estimate (+ bootstrap if boot > 0)."""
    scenario, rep, n, boot, specs_names, method_names, learners, study, learner_params = job
    seq = np.random.SeedSequence([BASE_SEED, SCENARIO_INDEX[scenario], rep])
    data_seq, boot_seq, method_seq = seq.spawn(3)
    data = SCENARIOS[scenario](np.random.default_rng(data_seq), n)
    boot_rng = np.random.default_rng(boot_seq)
    boot_index = [boot_rng.integers(0, n, n) for _ in range(boot)]
    ident = data.meta['identification']

    rows = []
    for specs_name, name, learner in expected_combos(specs_names, method_names, learners):
        models = choose_models(specs_name, data.meta, learner, name, learner_params)
        learner = learner_name(learner)
        row_label = label(name, ident)
        if len(learners) > 1 and uses_pi(name):
            row_label += f' ({learner})'
        row = dict(study=study, scenario=scenario, spec=specs_name, learner=learner,
                   method=name, label=row_label,
                   rep=rep, n=n, error='')
        rng, rng_boot = _method_rngs(method_seq, name)
        start = time.perf_counter()
        try:
            result = _estimate(name, data, models, rng)
        except MethodNotAvailable as exc:
            row['error'] = f'not available: {exc}'
            rows.append(row)
            continue
        except Exception as exc:  # record and keep the study running
            row['error'] = f'{type(exc).__name__}: {exc}'
            rows.append(row)
            continue
        row['seconds_point'] = time.perf_counter() - start
        row['estimate'] = result['estimate']
        if_se = result.get('if_se', '')
        row['if_se'] = if_se if if_se != '' and np.isfinite(if_se) else ''

        if not boot:
            rows.append(row)
            continue
        start = time.perf_counter()
        estimates, failed = [], 0
        for index in boot_index:
            try:
                estimates.append(_estimate(name, data.subset(index),
                                           models, rng_boot)['estimate'])
            except Exception:
                failed += 1
        row['seconds_boot'] = time.perf_counter() - start
        row['boot_ok'], row['boot_failed'] = len(estimates), failed
        if len(estimates) < MIN_BOOT_SUCCESS * boot:
            row['boot_error'] = f'{failed} of {boot} resamples failed'
        elif len(estimates) >= 2:
            row['boot_se'] = float(np.std(estimates, ddof=1))
            row['boot_lo'], row['boot_hi'] = np.percentile(estimates, [2.5, 97.5])
        rows.append(row)
    return rows


def warn_cv_bootstrap(methods, boot):
    """Warn once when cross-fitted methods are bootstrapped; the run goes on."""
    cv = [m for m in methods if m.startswith('CV')]
    if boot > 0 and cv:
        warnings.warn(
            f'Bootstrapping CV-TMLE methods ({", ".join(cv)}): resampled copies of one subject '
            'can fall in both a training fold and its validation fold, so the bootstrap SE/CI '
            'may be unreliable; the influence-function SE (if_se) is the intended SE.',
            UserWarning, stacklevel=2)


STUDY_GROUPS = ('paper_replication', 'families', 'many_covariates')


def run_name(study, scale, learner, reps, boot, n=DEFAULT_N, sizes=None, methods=None):
    """A run's folder, relative to the results folder.

    Runs are grouped by study family (paper_replication/, families/,
    many_covariates/; other studies are not grouped). A study run at several
    sample sizes keeps them all in one folder (raw.csv has an n column); a
    single non-default n is a suffix (_n100).
    """
    parts = [study, scale if scale else f'r{reps}_b{boot}']
    if n != DEFAULT_N and not (sizes is not None and len(sizes) > 1):
        parts.append(f'n{n}')
    if learner_name(learner) != 'spec':
        parts.append(learner)
    if methods:
        parts.append('-'.join(methods))
    group = next((g for g in STUDY_GROUPS if study.startswith(g)), None)
    return Path(group, '_'.join(parts)) if group else Path('_'.join(parts))


def check_settings(out_dir, settings):
    """Write settings.json for a new run; refuse to resume a different one."""
    path, raw = out_dir / 'settings.json', out_dir / 'raw.csv'
    settings = json.loads(json.dumps(settings, default=repr))   # e.g. a RandomState in learner_params
    if raw.exists() and not path.exists():
        sys.exit(f'{raw} has no settings.json (an older run), so it cannot be resumed safely. '
                 'Move it or pass another --out.')
    if raw.exists():
        old = json.loads(path.read_text())
        changed = [k for k in sorted(settings.keys() | old.keys()) if settings.get(k) != old.get(k)]
        if changed:
            sys.exit(f'{out_dir} was run with different settings: '
                     + ', '.join(f'{k} ({old.get(k)} vs {settings.get(k)})' for k in changed)
                     + '. Move it or pass another --out.')
    else:
        path.write_text(json.dumps(settings, indent=2) + '\n')


def completed_datasets(raw, expected):
    """The (scenario, rep, n) datasets with exactly the expected rows. Rows of any
    other dataset (a run stopped mid-write) are removed, so it is rerun."""
    with open(raw, newline='', errors='replace') as handle:   # a cut can split a character
        text = handle.read()
    rows = list(csv.DictReader(io.StringIO(text, newline='')))
    # A last row cut mid-write has no line end, or an unclosed quote. It can
    # still parse (a cut inside `error`, the last field), so drop it here.
    total = len(rows)
    if rows and (not text.endswith('\n') or text.count('"') % 2):
        rows.pop()
    datasets = {}
    for r in rows:
        datasets.setdefault((r['scenario'], r['rep'], r['n']), []).append(r)
    expected = sorted(expected)
    good = {key for key, group in datasets.items()
            if all(None not in r and None not in r.values() for r in group)
            and sorted((r['spec'], r['method'], r['learner']) for r in group) == expected}
    keep = [r for r in rows if (r['scenario'], r['rep'], r['n']) in good]
    if len(keep) < total or not text.endswith('\n'):
        temp = raw.with_suffix('.tmp')
        with open(temp, 'w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(keep)
        os.replace(temp, raw)
        print(f'{raw}: removed {total - len(keep)} rows of incomplete datasets')
    return {(scenario, int(rep), int(n)) for scenario, rep, n in good}


def main(argv=None, summarize=True):
    """Run a study, then summarize each run folder (summarize=False skips that)."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--study', choices=STUDIES, default='paper_replication')
    parser.add_argument('--scale', choices=SCALES, default=None,
                        help='preset reps/boot/n (default r1000_b0; paper = 1,000 x 1,000).')
    parser.add_argument('--reps', type=int)
    parser.add_argument('--boot', type=int)
    parser.add_argument('--jobs', type=int, default=os.cpu_count())
    parser.add_argument('--learner', choices=LEARNERS, default='spec',
                        help="TMLE's pi models: 'spec' (the spec's own) or an ML learner; "
                             "a study's 'learners' list takes precedence.")
    parser.add_argument('--methods', default=None,
                        help='comma-separated methods overriding the study list, e.g. TMLE,IPW.')
    parser.add_argument('--out', type=Path, default=HERE / 'results')
    parser.add_argument('--no-summarize', action='store_true',
                        help='skip summarizing (the Makefile does it as its own step).')
    args = parser.parse_args(argv)

    preset = SCALES[args.scale or 'r1000_b0']
    reps = args.reps or preset['reps']
    boot = preset['boot'] if args.boot is None else args.boot
    scale = args.scale if (args.scale and args.reps is None and args.boot is None) else None
    study = dict(STUDIES[args.study])
    # A study may set its own sample sizes (config.py); they share one run folder.
    sizes = study.get('sizes', [preset['n']])
    if args.methods:
        study['methods'] = [m.strip() for m in args.methods.split(',') if m.strip()]
    warn_cv_bootstrap(study['methods'], boot)

    # A study's learners (config.py) may be built-in names, model objects or
    # (name, model) pairs; rows and settings use their names.
    learners = list(study.get('learners', [args.learner]))
    try:
        names = [learner_name(learner) for learner in learners]
    except ValueError as error:
        sys.exit(str(error))
    if len(set(names)) != len(names):
        sys.exit(f'Learner names must be unique; got {names}. Name models with (name, model).')
    learner_params = study.get('learner_params') or {}
    unused = set(learner_params) - set(names)
    if unused:
        sys.exit(f"Study {args.study!r} has learner_params for {sorted(unused)}, which it does not use.")
    out_dir = _run(args, study, scale, reps, boot, sizes, learners, names, learner_params)
    if summarize and not args.no_summarize:
        from summarize import summarize_dir
        summarize_dir(out_dir)
    return out_dir


def _run(args, study, scale, reps, boot, sizes, learners, names, learner_params):
    """One run folder: every scenario x spec x method x learner at each sample size."""
    name = run_name(args.study, scale, args.learner if 'learners' not in study else 'spec',
                    reps, boot, sizes[0], sizes, study['methods'] if args.methods else None)
    out_dir = args.out / name
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / 'raw.csv'
    settings = {
        'study': args.study, 'scenarios': study['scenarios'], 'specs': study['specs'],
        'methods': study['methods'], 'learners': names, 'n': sizes[0] if len(sizes) == 1 else sizes,
        'reps': reps, 'boot': boot,
        'learner_settings': {name: learner_settings(learner, learner_params.get(name))
                             for name, learner in zip(names, learners)},
        'mi': {'m': M_IMPUTATIONS, 'iterations': MAX_ITERATIONS},
        'min_boot_success': MIN_BOOT_SUCCESS, 'base_seed': BASE_SEED, 'estimand_a': ESTIMAND_A,
    }
    check_settings(out_dir, settings)
    expected = expected_combos(study['specs'], study['methods'], names)
    done = completed_datasets(raw, expected) if raw.exists() else set()
    jobs = [(s, rep, n, boot, study['specs'], study['methods'], learners,
             args.study, learner_params)
            for n in sizes for s in study['scenarios'] for rep in range(reps) if (s, rep, n) not in done]
    print(f'{name}: {len(jobs)} of {reps * len(study["scenarios"]) * len(sizes)} '
          f'datasets to run (n={", ".join(map(str, sizes))}, bootstrap={boot}, jobs={args.jobs})')

    new_file = not raw.exists()
    with open(raw, 'a', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        if args.jobs == 1:
            for job in tqdm(jobs, desc='datasets', unit='dataset'):
                writer.writerows(run_task(job))
                handle.flush()
        else:
            try:
                pickle.dumps((learners, learner_params))
            except Exception as error:     # e.g. a lambda inside a model
                sys.exit(f'The learners cannot be sent to parallel jobs ({error}); '
                         'use --jobs 1 or a model without lambdas.')
            with ProcessPoolExecutor(args.jobs) as pool:
                futures = [pool.submit(run_task, job) for job in jobs]
                for future in tqdm(as_completed(futures), total=len(futures),
                                   desc='datasets', unit='dataset'):
                    writer.writerows(future.result())
                    handle.flush()
    print(f'Raw results: {raw}')
    return out_dir


if __name__ == '__main__':
    main()
