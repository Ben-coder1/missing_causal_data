"""Run a simulation study: scenarios x specs x methods x reps, with bootstrap.

Examples (from the simulations/ folder; see the Makefile for shortcuts):
    python run_study.py --study table3 --scale small
    python run_study.py --study table3 --scale full --jobs 8
    python run_study.py --study table3 --reps 50 --boot 200
    python run_study.py --study table3 --learner rf

Each (scenario, rep) is one task: the dataset and its bootstrap resamples
are shared by every spec and method (common random numbers). Rows are
appended to results/<run>/raw.csv as tasks finish, so an interrupted run
resumes where it stopped when started again with the same arguments.

CIs: Wald intervals from the bootstrap SE (estimate +/- 1.96 SE_boot) and
percentile intervals are both stored; summarize.py reports coverage for
each, plus EIF-based coverage for TMLE.
"""

import argparse
import csv
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_variable, '1')

import numpy as np
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from config import BASE_SEED, ESTIMAND_A, SCALES, STUDIES  # noqa: E402
from dgp import SCENARIOS  # noqa: E402
from methods import MethodNotAvailable, label, run_method  # noqa: E402
from nuisance import build_models  # noqa: E402
from nuisance.learners import LEARNERS, apply_learner, uses_pi  # noqa: E402

FIELDS = ['study', 'scenario', 'spec', 'learner', 'method', 'label',
          'rep', 'n', 'estimate', 'boot_se', 'boot_lo', 'boot_hi', 'boot_ok',
          'boot_failed', 'if_se', 'seconds_point', 'seconds_boot', 'error']

SCENARIO_INDEX = {name: i for i, name in enumerate(sorted(SCENARIOS))}


def _estimate(name, data, models, rng):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return run_method(name, data, models, ESTIMAND_A, rng)


def run_task(job):
    """One (scenario, rep): all specs x methods, point estimate + bootstrap."""
    scenario, rep, n, boot, specs, method_names, learner, study = job
    seq = np.random.SeedSequence([BASE_SEED, SCENARIO_INDEX[scenario], rep])
    data_seq, boot_seq, method_seq = seq.spawn(3)
    data = SCENARIOS[scenario](np.random.default_rng(data_seq), n)
    boot_rng = np.random.default_rng(boot_seq)
    boot_index = [boot_rng.integers(0, n, n) for _ in range(boot)]
    ident = data.meta['identification']

    rows = []
    for spec in specs:
        for name in method_names:
            models = build_models(spec, data.meta)
            method_data = data
            if learner != 'parametric' and uses_pi(name):
                models, method_data = apply_learner(models, data, learner)
            row = dict(study=study, scenario=scenario, spec=spec, learner=learner,
                       method=name, label=label(name, ident),
                       rep=rep, n=n, error='')
            rng = np.random.default_rng(method_seq.spawn(1)[0])
            start = time.perf_counter()
            try:
                result = _estimate(name, method_data, models, rng)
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
            row['if_se'] = result.get('if_se', '')

            start = time.perf_counter()
            estimates, failed = [], 0
            for index in boot_index:
                try:
                    estimates.append(_estimate(name, method_data.subset(index),
                                               models, rng)['estimate'])
                except Exception:
                    failed += 1
            row['seconds_boot'] = time.perf_counter() - start
            row['boot_ok'], row['boot_failed'] = len(estimates), failed
            if len(estimates) >= 2:
                row['boot_se'] = float(np.std(estimates, ddof=1))
                row['boot_lo'], row['boot_hi'] = np.percentile(estimates, [2.5, 97.5])
            rows.append(row)
    return rows


def run_name(study, scale, learner, reps, boot):
    parts = [study, scale if scale else f'r{reps}_b{boot}']
    if learner != 'parametric':
        parts.append(learner)
    return '_'.join(parts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--study', choices=STUDIES, default='table3')
    parser.add_argument('--scale', choices=SCALES, default=None,
                        help='preset reps/boot/n (full = the paper).')
    parser.add_argument('--reps', type=int)
    parser.add_argument('--boot', type=int)
    parser.add_argument('--n', type=int)
    parser.add_argument('--jobs', type=int, default=os.cpu_count())
    parser.add_argument('--learner', choices=LEARNERS, default='parametric',
                        help='learner for pi_A, pi_RA, pi_RL (step 3).')
    parser.add_argument('--methods', default=None,
                        help='comma-separated methods overriding the study list, e.g. TMLE,IPW.')
    parser.add_argument('--out', type=Path, default=HERE / 'results')
    args = parser.parse_args(argv)

    preset = SCALES[args.scale or 'small']
    reps = args.reps or preset['reps']
    boot = preset['boot'] if args.boot is None else args.boot
    n = args.n or preset['n']
    scale = args.scale if (args.scale and args.reps is None and args.boot is None
                           and args.n is None) else None
    study = dict(STUDIES[args.study])
    if args.methods:
        study['methods'] = [m.strip() for m in args.methods.split(',') if m.strip()]

    name = run_name(args.study, scale, args.learner, reps, boot)
    if args.methods:
        name += '_' + '-'.join(study['methods'])
    out_dir = args.out / name
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / 'raw.csv'
    done = set()
    if raw.exists():
        with open(raw) as handle:
            done = {(r['scenario'], int(r['rep'])) for r in csv.DictReader(handle)}
    jobs = [(s, rep, n, boot, study['specs'], study['methods'], args.learner,
             args.study)
            for s in study['scenarios'] for rep in range(reps) if (s, rep) not in done]
    print(f'{out_dir.name}: {len(jobs)} of {reps * len(study["scenarios"])} '
          f'datasets to run (n={n}, bootstrap={boot}, jobs={args.jobs})')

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
