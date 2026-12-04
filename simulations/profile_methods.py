"""Profile where each method spends its time.

Usage (from simulations/):
    python profile_methods.py --scenario III --n 2500 --repeats 20 --out results/profile

Runs each method `repeats` times on one simulated dataset under cProfile
(correct specification), writes <method>.txt with the top 25 functions by
cumulative time, and profile_heatmap.png showing the share of self time in
coarse components: logistic fitting, design building, package targeting,
imputation, and everything else.
"""

import argparse
import cProfile
import io
import os
import pstats
import sys
import warnings
from pathlib import Path

for _variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_variable, '1')

import numpy as np
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from config import STUDIES  # noqa: E402
from dgp import SCENARIOS  # noqa: E402
from methods import MethodNotAvailable, label, run_method  # noqa: E402
from nuisance import choose_models  # noqa: E402

COMPONENTS = ['logistic fitting', 'design building', 'package (TMLE/targeting)',
              'imputation (MI)', 'other']


def component(filename, function):
    name = Path(filename).name
    if name == 'fast_logistic.py' or function == 'logistic_mle':
        return 'logistic fitting'
    if name == 'specs.py':
        return 'design building'
    if name in ('TMLE-A.py', 'TMLE-B.py', 'link_function_suites.py', 'probability_helpers.py',
                'outcome_helpers.py', 'model_dictionaries.py'):
        return 'package (TMLE/targeting)'
    if name == 'mi.py':
        return 'imputation (MI)'
    return 'other'


def component_shares(stats):
    """Share of total self time (tottime) by component, in %.

    Self time is attributed to the file that runs it, so numpy work called
    from logistic_mle counts as 'other'; to keep that work with its caller we
    attribute builtin/C calls to the component of their callers.
    """
    totals = dict.fromkeys(COMPONENTS, 0.)
    for (filename, _, function), (_, _, tottime, _, callers) in stats.stats.items():
        own = component(filename, function)
        if own == 'other' and (filename == '~' or 'site-packages' in filename
                               or filename.startswith('<')) and callers:
            caller_time = {}
            for (c_file, _, c_func), values in callers.items():
                comp = component(c_file, c_func)
                caller_time[comp] = caller_time.get(comp, 0.) + values[3]
            total_caller = sum(caller_time.values())
            if total_caller > 0:
                for comp, value in caller_time.items():
                    totals[comp] += tottime * value / total_caller
                continue
        totals[own] += tottime
    grand = sum(totals.values()) or 1.
    return {k: 100 * v / grand for k, v in totals.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scenario', choices=SCENARIOS, default='III')
    parser.add_argument('--spec', default='correct')
    parser.add_argument('--n', type=int, default=2500)
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--methods', nargs='+', default=STUDIES['table3']['methods'])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=Path, default=HERE / 'results' / 'profile')
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    data = SCENARIOS[args.scenario](np.random.default_rng(args.seed), args.n)
    ident = data.meta['identification']
    shares, timings, labels = {}, {}, []
    for name in tqdm(args.methods, desc='methods', unit='method'):
        models = choose_models(args.spec, data.meta, method=name)
        method_label = label(name, ident)
        rng = np.random.default_rng(args.seed)
        profiler = cProfile.Profile()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                for _ in tqdm(range(args.repeats), desc=method_label, unit='fit', leave=False):
                    profiler.enable()
                    try:
                        run_method(name, data, models, 1, rng)
                    finally:
                        profiler.disable()
        except MethodNotAvailable as exc:
            (args.out / f'{method_label}.txt').write_text(f'not available: {exc}\n')
            continue
        stream = io.StringIO()
        stats = pstats.Stats(profiler, stream=stream)
        total = stats.total_tt
        stream.write(f'{method_label} on scenario {args.scenario}, n={args.n}, '
                     f'{args.repeats} repeats: {1000 * total / args.repeats:.1f} ms per fit\n\n')
        stats.sort_stats('cumulative').print_stats(25)
        (args.out / f'{method_label}.txt').write_text(stream.getvalue())
        shares[method_label] = component_shares(stats)
        timings[method_label] = 1000 * total / args.repeats
        labels.append(method_label)

    if labels:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        matrix = np.array([[shares[m][c] for c in COMPONENTS] for m in labels])
        fig, ax = plt.subplots(figsize=(9, 0.55 * len(labels) + 2.2))
        image = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=100, aspect='auto')
        ax.set_xticks(range(len(COMPONENTS)), COMPONENTS, rotation=20, ha='right')
        ax.set_yticks(range(len(labels)), [f'{m} ({timings[m]:.1f} ms/fit)' for m in labels])
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, f'{matrix[i, j]:.0f}%', ha='center', va='center', fontsize=9,
                        color='white' if matrix[i, j] > 55 else 'black')
        fig.colorbar(image, ax=ax, label='% of time')
        ax.set_title(f'Where time goes: scenario {args.scenario}, n={args.n}, {args.spec}')
        fig.tight_layout()
        fig.savefig(args.out / 'profile_heatmap.png', dpi=150)
        plt.close(fig)
    print(f'Profiles written to {args.out}')


if __name__ == '__main__':
    main()
