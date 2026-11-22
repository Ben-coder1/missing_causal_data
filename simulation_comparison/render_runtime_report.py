"""Render timing summaries, scaling figures, and the repository runtime report."""

import argparse
import html
import gzip
import hashlib
import colorsys
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MODE_LABELS = {'logistic': 'Logistic', 'neural_pi': 'Neural probabilities',
               'neural_all': 'Neural probabilities and outcomes'}
MODE_SHORT = {'logistic': 'logistic', 'neural_pi': 'neural pi', 'neural_all': 'neural all'}
COLORS = {'logistic': '#55738b', 'neural_pi': '#2d9478', 'neural_all': '#c68b42'}


def write_flamegraph_preview(folder):
    path = folder / 'flamegraphs.json.gz'
    if not path.exists():
        return
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        profiles = [profile for profile in json.load(stream) if profile['mode'] == 'logistic']
    fig, axes = plt.subplots(1, 2, figsize=(16, 9))
    for ax, profile in zip(axes, profiles):
        root = profile['tree']
        pending = [(root, 0, 0.)]
        maximum_depth = 0
        while pending:
            node, depth, left = pending.pop()
            width = 100 * node['value'] / root['value']
            maximum_depth = max(maximum_depth, depth)
            hue = int(hashlib.sha256(node['name'].encode()).hexdigest()[:6], 16) % 55 / 360
            color = colorsys.hsv_to_rgb(hue, .55, .96)
            if width > .03:
                ax.add_patch(Rectangle((left, depth), width, .94, facecolor=color,
                                       edgecolor='white', linewidth=.25))
                if width > 4:
                    label = node['name'][:max(2, int(width * .9))]
                    ax.text(left + .2, depth + .47, label, fontsize=5.8, va='center', clip_on=True)
            offset = left
            for child in node['children']:
                pending.append((child, depth + 1, offset))
                offset += 100 * child['value'] / root['value']
        ax.set_xlim(0, 100)
        ax.set_ylim(-.2, maximum_depth + 1.5)
        ax.set_xlabel('Share of attributed wall time (%)')
        ax.set_ylabel('Call stack depth')
        ax.set_title(profile['algorithm'].replace('TMLE', 'TMLE-') + ' logistic full fit', fontsize=12)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Baseline flamegraphs of complete estimator calls', fontsize=15)
    fig.text(.5, .015, 'All stack levels shown. Interactive selection, hover, and zoom: flamegraphs.html. '
             'Profiled durations are excluded from runtime medians.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, .95))
    fig.savefig(folder / 'flamegraph_preview.png', dpi=180)
    fig.savefig(folder / 'flamegraph_preview.svg')
    plt.close(fig)


def markdown_table(columns, records):
    lines = ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---'] * len(columns)) + ' |']
    lines.extend('| ' + ' | '.join(str(value).replace('|', '\\|') for value in row) + ' |' for row in records)
    return '\n'.join(lines)


def dimension_slice(summary, metadata, variable):
    selection = np.ones(len(summary), dtype=bool)
    for name, value in metadata['baseline'].items():
        if name != variable:
            selection &= summary[name].to_numpy() == value
    return summary[selection].sort_values(variable)


def write_figures(summary, metadata, folder):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    baseline = summary.copy()
    for name, value in metadata['baseline'].items():
        baseline = baseline[baseline[name] == value]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(3)
    for offset, algorithm, color in [(-.18, 'TMLEA', '#55738b'), (.18, 'TMLEB', '#2d9478')]:
        part = baseline[baseline.algorithm == algorithm].set_index('mode').loc[list(MODE_LABELS)]
        error = np.vstack((part.median_seconds - part.q25_seconds, part.q75_seconds - part.median_seconds))
        bars = ax.bar(x + offset, part.median_seconds, width=.32, yerr=error,
                      capsize=4, label=algorithm.replace('TMLE', 'TMLE-'), color=color)
        ax.bar_label(bars, labels=[f'{value:.3f}s' for value in part.median_seconds], padding=5, fontsize=9)
    ax.set_xticks(x, ['Logistic', 'Neural probabilities\nlogistic outcomes', 'Neural probabilities\nneural outcomes'])
    ax.set_ylabel('Full fit time in seconds')
    ax.set_title('Median runtime of complete Python estimator fits')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.15)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    ax.margins(y=.18)
    b = metadata['baseline']
    fig.text(.5, .015, f"n = {metadata['sample_size']:,}; L_O = {b['n_l_o']}; L_M = {b['n_l_m']}; "
             f"exposure levels and targets = {b['n_a_levels']}; whiskers show the interquartile range",
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(folder / 'baseline_runtime.png', dpi=180)
    fig.savefig(folder / 'baseline_runtime.svg')
    plt.close(fig)

    dimensions = [('n_l_m', 'Number of L_M columns'), ('n_a_levels', 'Exposure levels and targets'),
                  ('n_l_o', 'Number of L_O columns')]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax, (variable, label) in zip(axes, dimensions):
        part = dimension_slice(summary, metadata, variable)
        for mode, color in COLORS.items():
            for algorithm, style in [('TMLEA', '--'), ('TMLEB', '-')]:
                values = part[(part.algorithm == algorithm) & (part['mode'] == mode)].sort_values(variable)
                ax.plot(values[variable], values.median_seconds, linestyle=style,
                        marker='o' if algorithm == 'TMLEA' else 's',
                        markerfacecolor='white' if algorithm == 'TMLEA' else color,
                        color=color, label=f"{algorithm.replace('TMLE', 'TMLE-')}: {MODE_SHORT[mode]}")
                ax.fill_between(values[variable], values.q25_seconds, values.q75_seconds, color=color, alpha=.09)
        ax.set_yscale('log')
        ax.set_xticks(sorted(part[variable].unique()))
        ax.set_xlabel(label)
        ax.set_ylabel('Median seconds per fit (log scale)')
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.15, which='both')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, fontsize=9)
    fig.suptitle('Runtime as one input dimension changes', fontsize=15)
    fig.text(.5, .91, 'Solid lines and filled squares: TMLE-B     Dashed lines and hollow circles: TMLE-A',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .15, 1, .88))
    fig.savefig(folder / 'runtime_scaling.png', dpi=180)
    fig.savefig(folder / 'runtime_scaling.svg')
    plt.close(fig)
    return baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=HERE / 'results' / 'runtime_benchmark')
    parser.add_argument('--report', type=Path, default=HERE / 'RUNTIME_REPORT.md')
    args = parser.parse_args()
    folder = args.input.resolve()
    metadata = json.loads((folder / 'metadata.json').read_text())
    summary = pd.read_csv(folder / 'runtime_summary.csv')
    if summary.failures.sum():
        raise RuntimeError('Resolve failed benchmark fits before producing the final report.')
    baseline = write_figures(summary, metadata, folder)
    write_flamegraph_preview(folder)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    def relative(path):
        return os.path.relpath(path, args.report.parent).replace('\\', '/')

    rows = []
    ordered_baseline = baseline.copy()
    ordered_baseline['mode'] = pd.Categorical(ordered_baseline['mode'], categories=list(MODE_LABELS), ordered=True)
    for _, row in ordered_baseline.sort_values(['algorithm', 'mode']).iterrows():
        rows.append([row.algorithm.replace('TMLE', 'TMLE-'), MODE_LABELS[row['mode']],
                     f'{row.median_seconds:.4f}', f'{row.q25_seconds:.4f} to {row.q75_seconds:.4f}',
                     int(row.successful), int(row.warning_count)])
    baseline_table = markdown_table(['Estimator', 'Nuisance fits', 'Median seconds',
                                      'Interquartile range', 'Repeats', 'Warnings'], rows)
    b = metadata['baseline']
    document = [
        '# TMLE runtime profiling and scaling',
        f"Complete Python fits of TMLE-A and TMLE-B were timed on Python-generated data with "
        f"n = {metadata['sample_size']:,}. Each reported median uses {metadata['repeats']} unprofiled "
        'repeats on the same dataset. Both estimators and all model configurations receive identical '
        'data within each dimension setting.',
        '## Baseline runtime medians',
        f"The baseline has {b['n_l_o']} fully observed confounders, {b['n_l_m']} partially observed "
        f"confounders, and {b['n_a_levels']} exposure levels. Every exposure level is targeted.",
        baseline_table,
        f"![Median full fit runtimes]({relative(folder / 'baseline_runtime.png')})",
        'The logistic configuration uses the default unpenalized probability regressions and '
        'logistic outcome GLMs. Neural probabilities use a standardized, 16-unit MLP classifier '
        '(alpha 0.1, early stopping, maximum 500 iterations, random state 42). Neural outcomes use '
        'the existing fractional-response network with 8 hidden units, alpha 0.01, maximum 500 '
        'iterations, and random state 42. Targeting and link functions remain unchanged.',
        '## Runtime as dimensions change',
        'Each experiment varies one dimension while holding the other two at the baseline. '
        'The exposure experiment changes both the number of observed exposure classes and the '
        'number of requested targets, since every class is targeted. Its timing includes both '
        'multiclass probability fitting and the extra target-specific fits.',
        f"![Runtime scaling with confounders and exposure levels]({relative(folder / 'runtime_scaling.png')})",
        'Solid lines with filled squares show TMLE-B; dashed lines with hollow circles show '
        'TMLE-A. Lines show medians; shaded regions show the interquartile range. The vertical axis is '
        'logarithmic. All times are seconds per complete fit.',
        'Each dimension setting uses a separately generated dataset and seed. A larger L_M '
        'setting is not a smaller table with extra columns appended. The curves therefore '
        'include data-dependent fitting and optimizer stopping behavior as well as dimension '
        'changes. Five repeats measure runtime variation on one dataset per setting; a dip '
        'at four columns does not establish that adding columns makes the algorithm faster.',
    ]
    html_tables = []
    for variable, title in [('n_l_m', 'Partially observed confounders'),
                            ('n_a_levels', 'Exposure levels and targets'),
                            ('n_l_o', 'Fully observed confounders')]:
        part = dimension_slice(summary, metadata, variable).copy()
        part['configuration'] = part.algorithm.str.replace('TMLE', '', regex=False) + ' ' + part['mode'].map(MODE_SHORT)
        table = part.pivot(index=variable, columns='configuration', values='median_seconds')
        columns = [f'{algorithm} {MODE_SHORT[mode]}' for mode in MODE_LABELS for algorithm in ('A', 'B')]
        table = table[columns]
        records = [[int(index)] + [f'{value:.4f}' for value in row]
                   for index, row in table.iterrows()]
        document.extend(['### ' + title, markdown_table([title] + columns, records)])
        html_tables.append('<h2>' + html.escape(title) + '</h2>' + table.to_html(float_format=lambda value: f'{value:.4f}'))
    document.extend([
        '## Flamegraphs and raw profiles',
        f"[Open the interactive flamegraphs]({relative(folder / 'flamegraphs.html')}). "
        'Choose an estimator and model configuration, hover for times, click a frame to zoom, '
        'and use Reset to return to the full fit. Six baseline profiles cover both estimators '
        'and all three model configurations.',
        'The flamegraphs attribute wall time to Python stacks and C-call boundaries. Native '
        'numerical kernels are attributed to the calling boundary; they do not show native '
        'instruction stacks. Profiling adds overhead, so profiled durations are excluded from '
        'the median timing tables. Separate standard-library cProfile files and function tables '
        'are supplied for inspection with pstats or other viewers.',
        f"![Baseline flamegraph previews]({relative(folder / 'flamegraph_preview.png')})",
        '## Measurement and data generation',
        'One warmup fit precedes measurements for every estimator and configuration. Timed '
        'fits run serially with native BLAS/OpenMP thread pools limited to one thread. Each '
        'repeat rotates the order of the six configurations. The clock is perf_counter_ns. '
        'The timed region contains the complete public estimator call, including estimator '
        'copying, nuisance fits, prediction, targeting, and final averaging. Data generation, '
        'imports, configuration construction, plotting, and profiling are outside that region.',
        'The generator in [python_datagen.py](python_datagen.py) supplies normal covariates, '
        'a categorical softmax exposure, and a binary logistic outcome. Observation depends on '
        'fully observed confounders. The first L_O and L_M columns carry the exposure and '
        'outcome signals; additional columns are noise covariates. The target complete-confounder fraction is approximately '
        '70 percent and exposure observation approximately 85 percent. Repeats reuse the same '
        'data and fixed neural seeds: the spread measures runtime variation, rather than '
        'variation over independent simulated datasets. Dataset hashes verify that estimator '
        'calls leave the common inputs unchanged.',
        'Before masking, the L_M columns are independent N(0, 1) draws. For q L_M columns, '
        'the observation probability of each entry in row i is '
        '`expit(logit(0.7 ** (1/q)) + 0.15 * L_O[i, 0])`. Entries are masked independently '
        'conditional on L_O, with unobserved entries stored as NaN. The qth-root calibration '
        'approximately maintains the joint complete-confounder fraction as q changes.',
        'Future simulations that do not compare with the original R code should use the Python '
        'generator. Original-paper comparisons continue to use the saved R-generated datasets.',
        f"Environment: {metadata['python'].split()[0]} Python, {metadata['platform']}; "
        f"NumPy {metadata['numpy']}, SciPy {metadata['scipy']}, scikit-learn {metadata['sklearn']}, "
        f"statsmodels {metadata['statsmodels']}. These are measured runtimes on this machine, "
        'rather than complexity guarantees.',
        '## Reproduce',
        'From the repository root:',
        '```powershell\n& C:/Users/btmay/anaconda3/python.exe -B simulation_comparison/profile_runtime.py\n'
        '& C:/Users/btmay/anaconda3/python.exe -B simulation_comparison/render_runtime_report.py\n```',
        f"Raw timings: [timings.csv]({relative(folder / 'timings.csv')}). "
        f"Summary statistics: [runtime_summary.csv]({relative(folder / 'runtime_summary.csv')}). "
        f"Settings, input counts, versions, and source hashes: [metadata.json]({relative(folder / 'metadata.json')}).",
    ])
    if (folder / 'cprofile_functions.csv').exists():
        functions = pd.read_csv(folder / 'cprofile_functions.csv')
        hotspots, hotspot_rows = [], []
        for (algorithm, mode), part in functions.groupby(['algorithm', 'mode']):
            top = part.sort_values('self_seconds', ascending=False).head(3).copy()
            top['self_time_percent'] = 100 * top.self_seconds / part.self_seconds.sum()
            hotspots.append(top)
            first = top.iloc[0]
            label = Path(first['file']).name + ':' + first['function']
            hotspot_rows.append([algorithm.replace('TMLE', 'TMLE-'), MODE_LABELS[mode],
                                 '`' + label + '`', f"{first.self_time_percent:.1f}%"])
        pd.concat(hotspots).to_csv(folder / 'profile_hotspots.csv', index=False)
        position = document.index('## Measurement and data generation')
        document[position:position] = [
            'The largest self-time entry in each separate cProfile run is shown below. '
            'Self time excludes called functions, and these percentages describe the profiled '
            'fit rather than the repeated runtime medians. The top three entries per '
            'configuration are saved in profile_hotspots.csv.',
            markdown_table(['Estimator', 'Nuisance fits', 'Largest self-time entry', 'Share of profiled self time'],
                           hotspot_rows),
        ]
    args.report.write_text('\n\n'.join(document) + '\n', encoding='utf-8')
    baseline_html = pd.DataFrame(rows, columns=['Estimator', 'Nuisance fits', 'Median seconds',
                                               'Interquartile range', 'Repeats', 'Warnings']).to_html(index=False)
    page = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>TMLE runtime profiling and scaling</title>'
            '<style>body{font:15px system-ui;max-width:1250px;margin:35px auto;padding:0 24px;color:#17212b;line-height:1.5}'
            'table{border-collapse:collapse;font-size:13px;margin:20px 0}td,th{padding:7px 12px;border-bottom:1px solid #ddd;text-align:right}'
            'img{width:100%;height:auto}h1{font-size:28px}a{color:#236685}</style>'
            '<h1>TMLE runtime profiling and scaling</h1>'
            f"<p>n = {metadata['sample_size']:,}; {metadata['repeats']} repeats per setting; "
            'serial full fits with one native thread. Data generation and profiling are excluded from these timings.</p>'
            '<h2>Baseline medians</h2>' + baseline_html + '<img src="baseline_runtime.png" alt="Baseline runtime medians">'
            '<h2>Runtime scaling</h2><p>Only one dimension changes at a time. All exposure levels are targeted. '
            'Each dimension setting has a separately generated dataset, shared across estimators and '
            'configurations within that setting. Shading shows interquartile ranges; vertical axes '
            'use a logarithmic scale. Data-dependent optimization and runtime variation can produce '
            'nonmonotone curves.</p>'
            '<img src="runtime_scaling.png" alt="Runtime scaling">' + ''.join(html_tables)
            + '<h2>Profiles and methods</h2><p><a href="flamegraphs.html">Open interactive flamegraphs</a>. '
            'Profiled durations include instrumentation overhead and are separate from the unprofiled medians. '
            'The graphs show Python stacks and C-call boundaries.</p>'
            '<p><a href="../../RUNTIME_REPORT.md">Read the full methods and reproduction document</a> · '
            '<a href="runtime_summary.csv">Summary CSV</a> · <a href="timings.csv">All timings</a></p></html>')
    (folder / 'runtime_report.html').write_text(page, encoding='utf-8')
    print(f'Wrote {args.report} and {folder / "runtime_report.html"}')


if __name__ == '__main__':
    main()
