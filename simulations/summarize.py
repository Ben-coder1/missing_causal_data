"""Summarize raw study results into tables and heatmaps.

Usage (from simulations/):
    python summarize.py results/table3_r100_b100 [more run dirs ...]
(the Makefile runs it; summarize_dir(run_dir, plots=False) skips the plots)

For each (scenario, spec, method label) it reports, all x 100 where the
paper does: bias, empirical SE, mean bootstrap SE, 95% coverage from the
bootstrap Wald interval, the percentile interval and (TMLE-A/B and CV-TMLE-A/B
only) the EIF interval, plus runtime. For the table3 study the paper's Table 3 values are
joined alongside. Writes summary.csv, summary.md and heatmap_*.png into each
run directory, plus table3_comparison.md (ours / paper, laid out like the
paper's Table 3) when the paper's values are available.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from config import ESTIMAND_A  # noqa: E402
from dgp import SCENARIOS, TRUTH  # noqa: E402
from paper_values import PAPER_TABLE3  # noqa: E402

SPEC_ORDER = ['correct', 'misspecified_outcome', 'misspecified_exposure']
METHOD_ORDER = ['CC', 'MI', 'ICE', 'IPW', 'TMLE', 'CVTMLE']
# Notes printed under a table, keyed (scenario, spec, label).
FOOTNOTES = {}
Z = 1.959963984540054


def method_key(label):
    base, _, variant = str(label).partition('-')
    order = METHOD_ORDER.index(base) if base in METHOD_ORDER else len(METHOD_ORDER)
    return (order, variant)


def _num(frame, column):
    if column not in frame:
        return pd.Series(np.nan, index=frame.index)
    return pd.to_numeric(frame[column], errors='coerce')


def scenario_truth(scenario):
    """E(Y^a) for one scenario, from the scenario builder (exact or Monte Carlo)."""
    return SCENARIOS[scenario].truth(ESTIMAND_A)


def summarize_frame(raw, truth=None):
    """truth: a number, a {scenario: truth} dict, or None for each
    scenario's own truth from the builder."""
    raw = raw.copy()
    raw['error'] = raw.get('error', '').fillna('').astype(str)
    for column in ('estimate', 'boot_se', 'boot_lo', 'boot_hi', 'if_se',
                   'seconds_point', 'seconds_boot', 'boot_ok', 'boot_failed'):
        raw[column] = _num(raw, column)

    raw = raw.replace([np.inf, -np.inf], np.nan)
    if 'learner' in raw:      # results from before 'parametric' was renamed 'spec'
        raw['learner'] = raw['learner'].replace({'parametric': 'spec'})
        if 'label' in raw:
            raw['label'] = raw['label'].astype(str).str.replace(' (parametric)', ' (spec)', regex=False)
    key = [c for c in ('scenario', 'spec', 'label', 'rep') if c in raw]
    if 'rep' in raw and raw.duplicated(key).any():
        raise ValueError(f'{int(raw.duplicated(key).sum())} duplicate rows (same {", ".join(key)}).')
    for column, by in (('n', None), ('learner', 'label')):
        if column in raw and (raw[column].nunique() if by is None
                              else raw.groupby(by)[column].nunique().max()) > 1:
            raise ValueError(f'Rows mix different values of {column!r}; summarize one run at a time.')

    rows = []
    for (scenario, spec, label), group in raw.groupby(['scenario', 'spec', 'label'], sort=False):
        unavailable = group['error'].str.startswith('not available')
        # A row without a finite estimate is a failure even if no error was recorded.
        failed = ((group['error'] != '') | group['estimate'].isna()) & ~unavailable
        ok = group[(group['error'] == '') & group['estimate'].notna()]
        truth_s = (scenario_truth(scenario) if truth is None
                   else truth[scenario] if isinstance(truth, dict) else truth)
        row = {'scenario': scenario, 'spec': spec, 'label': label, 'truth': truth_s,
               'n_reps': len(ok), 'n_errors': int(failed.sum()),
               'available': not unavailable.all()}
        est = ok['estimate']
        if len(ok):
            row['bias_x100'] = 100 * (est.mean() - truth_s)
            row['emp_se_x100'] = 100 * est.std(ddof=1) if len(ok) > 1 else np.nan
            boot_se = ok['boot_se']
            row['boot_se_x100'] = 100 * boot_se.mean() if boot_se.notna().any() else np.nan
            has_boot = boot_se.notna()
            attempts = ok['boot_ok'].fillna(0).sum() + ok['boot_failed'].fillna(0).sum()
            if attempts > 0:
                row['n_boot_ci'] = int(has_boot.sum())
                row['boot_failed'] = int(ok['boot_failed'].fillna(0).sum())
                row['boot_fail_pct'] = 100 * row['boot_failed'] / attempts
            row['cp_wald'] = (100 * ((est - Z * boot_se <= truth_s) & (truth_s <= est + Z * boot_se))[has_boot].mean()
                              if has_boot.any() else np.nan)
            has_pct = ok['boot_lo'].notna() & ok['boot_hi'].notna()
            row['cp_percentile'] = (100 * ((ok['boot_lo'] <= truth_s) & (truth_s <= ok['boot_hi']))[has_pct].mean()
                                    if has_pct.any() else np.nan)
            has_if = ok['if_se'].notna()
            row['cp_eif'] = (100 * ((est - Z * ok['if_se'] <= truth_s) & (truth_s <= est + Z * ok['if_se']))[has_if].mean()
                             if has_if.any() else np.nan)
            row['n_eif_ci'] = int(has_if.sum())
            row['eif_se_x100'] = 100 * ok['if_se'].mean() if has_if.any() else np.nan
            row['ms_per_fit'] = 1000 * ok['seconds_point'].mean()
            if has_boot.any() and ok['boot_ok'].sum() > 0:
                n_boot = (ok['boot_ok'] + ok['boot_failed'].fillna(0)).replace(0, np.nan)
                row['s_per_bootstrap'] = ok['seconds_boot'].mean()
                row['ms_per_boot_fit'] = 1000 * (ok['seconds_boot'] / n_boot).mean()
        key = (scenario, spec, label)
        if key in PAPER_TABLE3:
            paper = PAPER_TABLE3[key]
            row.update(paper_bias=paper['bias'], paper_se=paper['se'], paper_cp=paper['cp'])
        rows.append(row)

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary
    summary['_s'] = summary['spec'].map(lambda s: SPEC_ORDER.index(s) if s in SPEC_ORDER else 99)
    summary['_m'] = summary['label'].map(method_key)
    scenario_order = list(dict.fromkeys(raw['scenario']))
    summary['_sc'] = summary['scenario'].map(scenario_order.index)
    summary = summary.sort_values(['_sc', '_s', '_m']).drop(columns=['_s', '_m', '_sc'])
    return summary.reset_index(drop=True)


def _fmt(value, digits=2):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ''
    if isinstance(value, (float, np.floating)):
        return f'{value:.{digits}f}'
    return str(value)


def to_markdown(summary, title):
    has_paper = 'paper_bias' in summary
    has_boot = summary.get('boot_fail_pct', pd.Series(dtype=float)).notna().any()
    has_eif = summary.get('cp_eif', pd.Series(dtype=float)).notna().any()
    columns = [('Method', 'label', 0), ('Reps', 'n_reps', 0), ('Bias', 'bias_x100', 2),
               ('Emp SE', 'emp_se_x100', 2)]
    if has_boot:
        columns += [('Boot SE', 'boot_se_x100', 2), ('CP Wald', 'cp_wald', 1),
                    ('CP pct', 'cp_percentile', 1),
                    ('Boot CIs', 'n_boot_ci', 0), ('Boot fail %', 'boot_fail_pct', 1)]
    if has_eif:
        columns += [('EIF SE', 'eif_se_x100', 2), ('CP EIF', 'cp_eif', 1),
                    ('EIF CIs', 'n_eif_ci', 0)]
    if has_paper:
        columns += [('Paper bias', 'paper_bias', 2), ('Paper SE', 'paper_se', 2),
                    ('Paper CP', 'paper_cp', 1)]
    columns += [('ms/fit', 'ms_per_fit', 1)]

    lines = [f'# {title}', '',
             f'Truth E(Y^a={ESTIMAND_A}) is shown per scenario. Bias and SE are x 100; '
             'CP is % of 95% intervals covering the truth. Emp SE is the SD of the '
             'estimates across datasets.', '']
    for (scenario, spec), group in summary.groupby(['scenario', 'spec'], sort=False):
        truth_line = (f'Truth {group["truth"].iloc[0]:.4f}.' if 'truth' in group else '')
        lines += [f'## Scenario {scenario}, {spec.replace("_", " ")}', '', truth_line, '',
                  '| ' + ' | '.join(c[0] for c in columns) + ' |',
                  '|' + '|'.join(['---'] + ['---:'] * (len(columns) - 1)) + '|']
        for _, row in group.iterrows():
            if not row.get('available', True):
                cells = [row['label'], 'not available'] + [''] * (len(columns) - 2)
            else:
                cells = [_fmt(row.get(col), d)
                         for _, col, d in columns]
                if row.get('n_errors', 0):
                    cells[1] += f' ({int(row["n_errors"])} failed)'
            lines.append('| ' + ' | '.join(cells) + ' |')
        lines.append('')
        for label in group['label']:
            text = FOOTNOTES.get((scenario, spec, label))
            if text:
                lines += [f'Note: {text}', '']
    return '\n'.join(lines)


def comparison_markdown(summary):
    """Ours / paper in the layout of the paper's Table 3 (specs across)."""
    specs = [s for s in SPEC_ORDER if s in set(summary['spec'])]
    has_boot = summary.get('cp_wald', pd.Series(dtype=float)).notna().any()
    cp_col = 'cp_wald' if has_boot else 'cp_eif'
    cp_note = ('Our CP is from the bootstrap Wald interval.' if has_boot else
               'Our CP is from the influence-function interval (TMLE-A/B and CV-TMLE-A/B only; the other '
               'methods have no per-dataset interval without a bootstrap).')
    reps = int(summary['n_reps'].max())
    lines = ['# Table 3 replication: ours vs paper', '',
             f'{reps} datasets per scenario. Each cell is **ours / paper**. Bias and SE x 100; '
             'our SE is the empirical SE (SD of the estimates across datasets). '
             f'{cp_note} The paper\'s CP is from a 1,000-resample bootstrap. '
             f'Truth E(Y^1) = {TRUTH[ESTIMAND_A]:.4f}.', '']
    header = ['Scenario', 'Method']
    for k, _ in enumerate(specs, 1):
        tag = ['i', 'ii', 'iii'][k - 1]
        header += [f'Bias ({tag})', f'SE ({tag})', f'CP ({tag})']
    lines += ['| ' + ' | '.join(header) + ' |',
              '|---|---|' + '|'.join(['---:'] * (len(header) - 2)) + '|']
    notes = []
    for scenario, group in summary.groupby('scenario', sort=False):
        labels = sorted(group['label'].unique(), key=method_key)
        for i, label in enumerate(labels):
            cells = []
            for spec in specs:
                row = group[(group['label'] == label) & (group['spec'] == spec)]
                if row.empty:
                    cells += ['', '', '']
                    continue
                row = row.iloc[0]
                f = lambda col, d: _fmt(row.get(col), d) or '\u2014'  # noqa: E731
                mark = ''
                if (scenario, spec, label) in FOOTNOTES:
                    mark = '\u2020' * (len(notes) + 1)
                    notes.append(f'{mark} {scenario}, {spec.replace("_", " ")}, {label}: '
                                 f'{FOOTNOTES[(scenario, spec, label)]}')
                cells += [f'{f("bias_x100", 2)} / {f("paper_bias", 2)}{mark}',
                          f'{f("emp_se_x100", 2)} / {f("paper_se", 2)}',
                          f'{f(cp_col, 1)} / {f("paper_cp", 1)}']
            name = scenario if i == 0 else ''
            lines.append(f'| {name} | {label} | ' + ' | '.join(cells) + ' |')
    names = {'correct': 'correctly specified', 'misspecified_outcome': 'misspecified outcome model',
             'misspecified_exposure': 'misspecified exposure model'}
    lines += ['', '; '.join(f'({t}) {names[s]}' for t, s in zip(['i', 'ii', 'iii'], specs)) + '.']
    if notes:
        lines += [''] + notes
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------- heatmaps
def _pivot(summary, column):
    frame = summary[summary['available']].copy()
    frame['row'] = frame['scenario'].astype(str) + ' / ' + frame['spec'].str.replace('_', ' ')
    rows = list(dict.fromkeys(frame['row']))
    cols = sorted(frame['label'].unique(), key=method_key)
    table = frame.pivot_table(index='row', columns='label', values=column, aggfunc='first')
    return table.reindex(index=rows, columns=cols)


def _heatmap(ax, table, cmap, norm, fmt, cbar_label, fig):
    data = table.to_numpy(dtype=float)
    masked = np.ma.masked_invalid(data)
    image = ax.imshow(masked, cmap=cmap, norm=norm, aspect='auto')
    ax.set_xticks(range(table.shape[1]), table.columns, rotation=30, ha='right')
    ax.set_yticks(range(table.shape[0]), table.index)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            value = data[i, j]
            if np.isnan(value):
                ax.text(j, i, 'n/a', ha='center', va='center', fontsize=8, color='0.5')
                continue
            rgba = image.cmap(image.norm(value))
            luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            ax.text(j, i, fmt.format(value), ha='center', va='center', fontsize=8,
                    color='black' if luminance > 0.5 else 'white')
    fig.colorbar(image, ax=ax, label=cbar_label, shrink=0.8)


def make_heatmaps(summary, out_dir, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, TwoSlopeNorm

    def figure(table, n_panels=1):
        width = max(6, 1.0 * table.shape[1] * n_panels + 3.5)
        height = max(3, 0.45 * table.shape[0] + 1.8)
        return plt.subplots(1, n_panels, figsize=(width, height), squeeze=False)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out_dir / name, dpi=150)
        plt.close(fig)

    written = []
    bias = _pivot(summary, 'bias_x100')
    if bias.notna().any().any():
        limit = max(np.nanmax(np.abs(bias.to_numpy(float))), 0.5)
        fig, axes = figure(bias)
        _heatmap(axes[0, 0], bias, 'RdBu_r', TwoSlopeNorm(0, -limit, limit), '{:.2f}',
                 'Bias x 100', fig)
        axes[0, 0].set_title(f'{title}: bias x 100')
        save(fig, 'heatmap_bias.png')
        written.append('heatmap_bias.png')

    cov_column = 'cp_wald' if summary.get('cp_wald', pd.Series(dtype=float)).notna().any() else 'cp_eif'
    coverage = _pivot(summary, cov_column) if cov_column in summary else None
    if coverage is not None and coverage.notna().any().any():
        low = min(np.nanmin(coverage.to_numpy(float)), 80)
        fig, axes = figure(coverage)
        _heatmap(axes[0, 0], coverage, 'RdYlGn', TwoSlopeNorm(95, low, 100), '{:.1f}',
                 'Coverage %', fig)
        source = 'bootstrap Wald' if cov_column == 'cp_wald' else 'EIF'
        axes[0, 0].set_title(f'{title}: 95% CI coverage ({source})')
        save(fig, 'heatmap_coverage.png')
        written.append('heatmap_coverage.png')

    se = _pivot(summary, 'emp_se_x100')
    if se.notna().any().any():
        fig, axes = figure(se)
        _heatmap(axes[0, 0], se, 'viridis', Normalize(np.nanmin(se.to_numpy(float)),
                                                      np.nanmax(se.to_numpy(float))),
                 '{:.2f}', 'Empirical SE x 100', fig)
        axes[0, 0].set_title(f'{title}: empirical SE x 100')
        save(fig, 'heatmap_se.png')
        written.append('heatmap_se.png')

    runtime = _pivot(summary, 'ms_per_fit')
    if runtime.notna().any().any():
        boot = _pivot(summary, 's_per_bootstrap') if 's_per_bootstrap' in summary else None
        panels = 2 if boot is not None and boot.notna().any().any() else 1
        fig, axes = figure(runtime, panels)
        values = runtime.to_numpy(float)
        _heatmap(axes[0, 0], runtime, 'magma_r', Normalize(0, np.nanmax(values)), '{:.1f}',
                 'ms per point estimate', fig)
        axes[0, 0].set_title('Runtime: ms per point estimate')
        if panels == 2:
            _heatmap(axes[0, 1], boot, 'magma_r', Normalize(0, np.nanmax(boot.to_numpy(float))),
                     '{:.1f}', 's per full bootstrap', fig)
            axes[0, 1].set_title('Runtime: s per bootstrap (all resamples)')
            axes[0, 1].set_yticks([])
        save(fig, 'heatmap_runtime.png')
        written.append('heatmap_runtime.png')
    return written


def summarize_dir(run_dir, plots=True):
    run_dir = Path(run_dir)
    raw = pd.read_csv(run_dir / 'raw.csv', keep_default_na=True)
    summary = summarize_frame(raw)
    summary.to_csv(run_dir / 'summary.csv', index=False)
    (run_dir / 'summary.md').write_text(to_markdown(summary, run_dir.name))
    extra = ''
    if 'paper_bias' in summary and summary['paper_bias'].notna().any():
        (run_dir / 'table3_comparison.md').write_text(comparison_markdown(summary))
        extra = ', table3_comparison.md'
    written = make_heatmaps(summary, run_dir, run_dir.name) if plots and not summary.empty else []
    print(f'{run_dir}: summary.csv, summary.md{extra}' + (', ' + ', '.join(written) if written else ''))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dirs', nargs='+', type=Path)
    args = parser.parse_args(argv)
    for run_dir in args.run_dirs:
        summarize_dir(run_dir)


if __name__ == '__main__':
    main()
