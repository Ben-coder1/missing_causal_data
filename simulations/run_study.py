"""Run a simulation study: scenarios x specs x methods x reps, optionally with bootstrap.

Run it through the Makefile (make paper-replication, make paper-replication-boot,
make families, ...).
By default a run has 1,000 datasets and no bootstrap (scale r1000_b0). Studies,
sample sizes and learner settings are set in Python, in config.py. Each run
folder is summarized when it finishes (summarize.py).

Each (scenario, rep) is one task: the dataset and its bootstrap resamples
are shared by every spec and method (common random numbers). Rows are
appended to results/<group>/<run>/raw.csv as tasks finish (see run_name for
the folder names), so an interrupted run resumes where it stopped when
started again with the same arguments and unchanged code. settings.json
records the settings and a fingerprint of the simulation code (code_hash);
if either differs, the run folder is deleted and the run starts over.

CIs: with a bootstrap (boot > 0), Wald intervals from the bootstrap SE
(estimate +/- 1.96 SE_boot) and percentile intervals are stored for every
method. TMLE-A/B and CV-TMLE-A/B also store the influence-function SE
(if_se), which gives their only intervals in no-bootstrap runs (the
default). summarize.py reports coverage for each available interval.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import pickle
import shutil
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


def code_files():
    """The source files a run's results depend on (the Makefile's SIMULATION list).

    Returns:
    sorted list of Paths: config.py, run_study.py and _package.py, every .py
    file in dgp/, methods/ and nuisance/, and the missing_tmle package's .py
    files.
    """
    package = HERE.parent / 'missing_tmle' / 'src' / 'missing_tmle'
    files = [HERE / 'config.py', HERE / 'run_study.py', HERE / '_package.py']
    for folder in (HERE / 'dgp', HERE / 'methods', HERE / 'nuisance', package):
        files += folder.glob('*.py')
    return sorted(files)


def code_hash():
    """A fingerprint of the simulation code: the first 16 hex digits of the
    SHA-256 of every code_files() path (relative to the repository) and its
    bytes. Any edit, docstrings and comments included, changes it."""
    digest = hashlib.sha256()
    for path in code_files():
        digest.update(str(path.relative_to(HERE.parent)).encode() + b'\0')
        digest.update(path.read_bytes() + b'\0')
    return digest.hexdigest()[:16]


# Fingerprint taken before the study code is imported, so it describes the code
# this process runs (an edit made later in a long run does not change it).
CODE_HASH = code_hash()


from config import (BASE_SEED, CV_FOLDS, DEFAULT_N, DEFAULT_SCALE, TARGET_EXPOSURE,  # noqa: E402
                    MANY_COVARIATES_OUTCOME_RIDGE, MI_IMPUTATIONS, MI_ITERATIONS,
                    MIN_BOOT_SUCCESS, PROBABILITY_BOUND, SCALES, STUDIES, STUDY_GROUPS)
from dgp import PAPER_SCENARIOS, SCENARIOS  # noqa: E402
from methods import MethodNotAvailable, label, parse, run_method  # noqa: E402
from nuisance import choose_models  # noqa: E402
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
    """run_method with warnings silenced; raises FloatingPointError for a non-finite estimate."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        result = run_method(name, data, models, TARGET_EXPOSURE, rng)
    if not np.isfinite(result['estimate']):
        raise FloatingPointError('non-finite estimate')
    return result


def expected_combos(specs_names, method_names, learners):
    """(spec, method, learner) rows of one dataset. TMLE and CVTMLE run once per
    learner; other methods use the spec's models.

    Keyword arguments:
    specs_names -- list of spec names.
    method_names -- list of method names.
    learners -- list of learners (names, model objects or (name, model)
        pairs; pass names when the result is compared with raw.csv rows).

    Returns:
    list of (spec, method, learner) tuples, learner being 'spec' for
    methods other than TMLE/CVTMLE.
    """
    return [(specs_name, name, learner) for specs_name in specs_names for name in method_names
            for learner in (learners if uses_pi(name) else ['spec'])]


def _method_rngs(method_seq, name):
    """Point-estimate and bootstrap streams, fixed by the method's name (so
    the grid's order does not matter, and MI is paired across specs).

    Keyword arguments:
    method_seq -- the dataset's SeedSequence for methods.
    name -- method name.

    Returns:
    [rng, rng_boot], two numpy Generators.
    """
    seq = np.random.SeedSequence(method_seq.entropy,
                                 spawn_key=method_seq.spawn_key + (zlib.crc32(name.encode()),))
    return [np.random.default_rng(s) for s in seq.spawn(2)]


def run_task(job):
    """One (scenario, rep, n): all specs x methods, point estimate (+ bootstrap if boot > 0).

    The dataset is drawn from a seed fixed by (BASE_SEED, scenario, rep), so
    it does not depend on n's position, the job order or the other settings.
    A method whose estimate fails gets a row with `error` set and the run
    goes on; an error while building the working models (choose_models) is
    raised.

    Keyword arguments:
    job -- tuple (scenario, rep, n, boot, specs_names, method_names,
        learners, study, learner_params): scenario name, rep index, sample
        size, bootstrap resamples (0 = none), lists of specs and methods,
        learners as in config.STUDIES (names, model objects or pairs), the
        study name (written in each row) and {learner name: settings}.

    Returns:
    list of dicts, one per (spec, method, learner) row, with FIELDS keys
    (missing keys are written as empty cells). estimate and if_se are
    floats or absent; error is '' on success, 'not available: ...' when
    the method has no variant for the scenario, else the exception.
    boot_error is set when fewer than MIN_BOOT_SUCCESS of the resamples
    succeeded, and then boot_se, boot_lo and boot_hi are left empty.
    """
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


def run_name(study, scale, learner, reps, boot, n=DEFAULT_N, sizes=None, methods=None):
    """A run's folder, relative to the results folder.

    Runs are grouped by study family (config.STUDY_GROUPS: paper_replication/,
    families/, many_covariates/; a study goes in the first group its name starts with,
    and other studies are not grouped). A study run at several sample sizes
    keeps them all in one folder (raw.csv has an n column); a single
    non-default n is a suffix (_n100).

    Keyword arguments:
    study -- the study name, e.g. 'families_n'.
    scale -- the scale name, or None when --reps/--boot were given (then
        r<reps>_b<boot> is used).
    learner -- the --learner value; anything but 'spec' is added as a suffix.
    reps -- datasets per scenario.
    boot -- bootstrap resamples.
    n -- the (first) sample size (default DEFAULT_N).
    sizes -- the study's sample sizes, or None (default None).
    methods -- methods from --methods, added as a suffix joined by '-'
        (default None: the study's own methods, no suffix).

    Returns:
    Path such as families/families_n_r500_b0 or
    many_covariates/many_covariates_r500_b0_n100.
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
    """Write settings.json for a new run; start a changed run over.

    Keyword arguments:
    out_dir -- the run folder (Path).
    settings -- the run's settings dict; values JSON cannot hold (e.g. a
        model object) are stored as their repr.

    Returns:
    None. When raw.csv exists and settings.json matches the settings
    exactly, nothing changes and the run resumes. When raw.csv exists and
    settings.json is missing, unreadable or differs in any key (a key
    present on one side only counts as a difference; code_hash included),
    everything in out_dir is deleted (raw.csv, summaries, plots) and the run
    starts from scratch, with a line saying why. Writes out_dir/settings.json
    whenever the run starts fresh.
    """
    path, raw = out_dir / 'settings.json', out_dir / 'raw.csv'
    settings = json.loads(
        json.dumps(settings, default=repr)
    )  # e.g. a RandomState in learner_params
    if raw.exists():
        try:
            old = json.loads(path.read_text())
        except (OSError, ValueError):
            old = None
        if old is None:
            reason = 'its settings.json is missing or unreadable'
        else:
            changed = [k for k in sorted(settings.keys() | old.keys())
                       if k not in settings or k not in old or settings[k] != old[k]]
            reason = 'changed: ' + ', '.join(
                f'{k} ({old.get(k)} -> {settings.get(k)})' for k in changed) if changed else ''
        if not reason:
            return
        print(f'{out_dir}: starting over, {reason}')
        shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
    path.write_text(json.dumps(settings, indent=2) + '\n')


def completed_datasets(raw, expected):
    """The (scenario, rep, n) datasets with exactly the expected rows. Rows of any
    other dataset (a run stopped mid-write) are removed, so it is rerun.

    Keyword arguments:
    raw -- path of the run's raw.csv (with a FIELDS header).
    expected -- (spec, method, learner name) tuples one dataset should have,
        from expected_combos.

    Returns:
    set of (scenario, rep, n) with rep and n as ints. Rewrites raw (through
    a .tmp file) when it drops rows or the file does not end in a newline.
    """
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
    """Run a study, then summarize its run folder.

    Options (python run_study.py --help): --study, --scale (or --reps and
    --boot, which override the scale's and drop its name from the folder),
    --jobs, --learner, --methods (comma-separated), --out (the results
    folder), --no-summarize and --restart-finished (start a run folder over
    when it already holds every dataset; the Makefile passes it, so a step
    whose completion stamp is missing redoes a finished run instead of
    finding nothing to do). Bad learner settings in the study exit with
    a message.

    Keyword arguments:
    argv -- command-line arguments as a list (default None: sys.argv).
    summarize -- summarize the run folder afterwards; --no-summarize also
        skips it (default True).

    Returns:
    Path of the run folder.
    """
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--study', choices=STUDIES, default='paper_replication')
    parser.add_argument('--scale', choices=SCALES, default=None,
                        help=f'preset reps/boot/n (default {DEFAULT_SCALE}; paper = 1,000 x 1,000).')
    parser.add_argument('--reps', type=int)
    parser.add_argument('--boot', type=int)
    parser.add_argument('--jobs', type=int, default=os.cpu_count())
    parser.add_argument('--learner', choices=LEARNERS, default='spec',
                        help="TMLE's probability models: 'spec' (the spec's own) or an ML learner; "
                             "a study's 'learners' list takes precedence.")
    parser.add_argument('--methods', default=None,
                        help='comma-separated methods overriding the study list, e.g. TMLE,IPW.')
    parser.add_argument('--out', type=Path, default=HERE / 'results')
    parser.add_argument('--no-summarize', action='store_true',
                        help='skip summarizing (the Makefile does it as its own step).')
    parser.add_argument('--restart-finished', action='store_true',
                        help='start the run over if its folder already holds every dataset '
                             '(an unfinished run still resumes); the Makefile passes it.')
    args = parser.parse_args(argv)

    preset = SCALES[args.scale or DEFAULT_SCALE]
    reps = args.reps or preset['reps']
    boot = preset['boot'] if args.boot is None else args.boot
    scale = args.scale if (args.scale and args.reps is None and args.boot is None) else None
    study = dict(STUDIES[args.study])
    # A study may set its own sample sizes (config.py); they share one run folder.
    sizes = study.get('sizes', [preset['n']])
    if args.methods:
        study['methods'] = [m.strip() for m in args.methods.split(',') if m.strip()]
    try:                                  # before the names go into a folder name
        for method in study['methods']:
            parse(method)
    except ValueError as error:
        sys.exit(str(error))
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
    """One run folder: every scenario x spec x method x learner at each sample size.

    Keyword arguments:
    args -- the parsed command-line arguments.
    study -- the study's dict from config.STUDIES (methods possibly replaced
        by --methods).
    scale -- the scale name, or None when --reps/--boot were given.
    reps -- datasets per scenario.
    boot -- bootstrap resamples per dataset.
    sizes -- list of sample sizes.
    learners -- the learners (names, model objects or pairs).
    names -- their names, in the same order.
    learner_params -- {learner name: settings}.

    Returns:
    Path of the run folder. Creates it, checks settings.json (deleting the
    folder's contents to start over when the settings or the code changed,
    or with --restart-finished when every dataset is already done),
    and appends to raw.csv, skipping datasets already complete; exits if the learners
    cannot be pickled for parallel jobs.
    """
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
        'mi': {'m': MI_IMPUTATIONS, 'iterations': MI_ITERATIONS},
        'cv_folds': CV_FOLDS, 'probability_bound': PROBABILITY_BOUND,
        'many_covariates_outcome_ridge': MANY_COVARIATES_OUTCOME_RIDGE,
        'min_boot_success': MIN_BOOT_SUCCESS, 'base_seed': BASE_SEED, 'estimand_a': TARGET_EXPOSURE,
        'code_hash': CODE_HASH,
    }
    check_settings(out_dir, settings)
    expected = expected_combos(study['specs'], study['methods'], names)
    done = completed_datasets(raw, expected) if raw.exists() else set()
    every = {(s, rep, n) for n in sizes for s in study['scenarios'] for rep in range(reps)}
    if args.restart_finished and done and every <= done:
        print(f'{out_dir}: starting over, it already holds a finished run')
        shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True)
        check_settings(out_dir, settings)
        done = set()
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
