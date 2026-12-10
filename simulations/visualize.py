"""Violin plots of the estimates in a run folder, centred on the truth.

    python visualize.py results/paper_replication/paper_replication_r1000_b0 [more run dirs ...]
    python visualize.py              # every folder under results/ with a raw.csv
(the Makefile's `make visualize` runs the second form)

For each spec it writes violins_<spec>.png into the run folder: one panel per
scenario, one violin per model. A run with several sample sizes gets
violins_by_n_<spec>.png instead, with a row per scenario and a column per n,
each panel on its own scale. Each model (method x learner) has its own
color in every panel, named in one legend at the top; the exposure and B variants of
a method share a color, and each panel's title says which variant it uses.
The titles say what was simulated: the study, estimand, number of datasets
and n, the working models (spec), and each scenario's data-generating shape
and missingness structure. The dashed line is the scenario's truth, and each
panel's y-axis is symmetric around it, so the truth sits in the middle. The
short horizontal line in each violin is the mean.
"""

import argparse
import json
import re
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dgp import SCENARIOS  # noqa: E402
from summarize import METHOD_ORDER, scenario_truth  # noqa: E402

COLORS = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647',
          '#8c6d31', '#5f6b7a']
TEXT, SECONDARY, GRID = '#191919', '#666666', '#e7e7e7'
MAX_MODELS_PER_PANEL = 8
TRIM = (0.005, 0.995)  # quantiles used for the y-limits, so one outlier cannot flatten a panel
PAD = 1.05
LEARNER_NAMES = {'logistic_main': 'main-effects logistic', 'spline': 'spline logistic',
                 'spline_int2': 'spline + 2-way interactions', 'spline_int3': 'spline + 3-way interactions',
                 'mlp': 'MLP', 'hal': 'HAL'}
STUDY_NAMES = {
    'paper_replication': 'Paper replication (Wen and McGee, Table 3)',
    'paper_replication_no_mi': 'Paper replication without MI (Wen and McGee, Table 3)',
    'table3': 'Paper replication (Wen and McGee, Table 3)',
    'families': 'D1-D4 families',
    'families_with_cv': 'D1-D4 families, TMLE vs cross-fitted TMLE',
    'families_tmle_and_cv': 'D1-D4 families, TMLE vs cross-fitted TMLE',
    'families_cv_only': 'D1-D4 families, cross-fitted TMLE',
    'families_positivity': 'Positivity dial on D2-I',
    'families_missing': 'Share of exposure missing, on D2-I',
    'families_n': 'Sample size',
    'families_missing_shape': 'Missingness shape x exposure shape',
    'many_covariates': 'Ten covariates, small n',
    'many_covariates_t5': 'Ten heavy-tailed covariates, small n',
    'many_covariates_large_n': 'Ten covariates, large n',
}
SPEC_NAMES = {
    'correct': 'all working models correctly specified',
    'misspecified_outcome': 'outcome model misspecified, the others correct',
    'misspecified_exposure': 'exposure model misspecified, the others correct',
    'main_effects': 'outcome model: main-effects logistic; probability models fitted by each learner',
    'true_outcome': 'outcome model: the generating terms (correct); probability models fitted by each learner',
}
PAPER_SCENARIOS = {
    'I': 'exposure and missing_confounders missing together, MAR given observed_confounders',
    'II': 'exposure and missing_confounders missing separately (I_A holds)',
    'III': 'exposure, L_M1 and L_M2 missing separately (I_B holds)',
}
FAMILY_SHAPES = {'D1': 'linear exposure, linear outcome', 'D2': 'nonlinear exposure, linear outcome',
                 'D3': 'linear exposure, nonlinear outcome', 'D4': 'nonlinear exposure and outcome'}
STRUCTURES = {'I': 'exposure and missing_confounders missing together',
              'IA': 'exposure and missing_confounders missing separately (I_A)',
              'IB': 'exposure, L_M1, L_M2 missing separately (I_B)'}


def load_estimates(run_dir):
    """The successful estimates of a run, with the columns the plots need.

    Keyword arguments:
    run_dir -- a run folder containing raw.csv (needs scenario, spec,
        method, label and estimate columns; error, learner and n are
        optional).

    Returns:
    exposure DataFrame with columns scenario, spec, method, learner, label, n and
    estimate (float), one row per successful estimate: rows with an error or
    a non-finite estimate are dropped. Without a learner column every row
    gets 'spec'; without an n column, n is NaN.
    """
    raw = pd.read_csv(Path(run_dir) / 'raw.csv', keep_default_na=True)
    raw['estimate'] = pd.to_numeric(raw['estimate'], errors='coerce')
    error = raw['error'].astype('string').fillna('') if 'error' in raw else pd.Series('', index=raw.index)
    ok = (error == '') & np.isfinite(raw['estimate'])
    if 'learner' not in raw:
        raw['learner'] = 'spec'
    if 'n' not in raw:
        raw['n'] = np.nan
    return raw.loc[ok, ['scenario', 'spec', 'method', 'learner', 'label', 'n', 'estimate']].copy()


def model_order(frame):
    """The models (labels) of a run in plotting order.

    Keyword arguments:
    frame -- estimates from load_estimates

    Returns:
    A list of labels: methods in summarize.METHOD_ORDER, then learners in the
    order they first appear in raw.csv (the study's order).
    """
    learners = list(dict.fromkeys(frame['learner']))
    models = frame[['method', 'learner', 'label']].drop_duplicates('label')

    def key(row):
        method = row.method if row.method in METHOD_ORDER else None
        return (METHOD_ORDER.index(method) if method else len(METHOD_ORDER),
                row.label.split(' ')[0], learners.index(row.learner))
    return [row.label for row in sorted(models.itertuples(), key=key)]


def _variant(label, method):
    """The variant letter of a label ('TMLE-B (spline)' -> 'B'), or ''."""
    head = label.split(' ')[0]
    return head[len(method) + 1:] if head.startswith(method + '-') else ''


def model_kinds(frame, models):
    """The model kinds (method x learner) of a run, with their legend names.

    Keyword arguments:
    frame -- estimates from load_estimates
    models -- labels in plotting order, from model_order

    Returns:
    A dict (method, learner) -> legend name, in plotting order, e.g.
    ('TMLE', 'spline') -> 'TMLE-A/B, spline logistic'. The exposure and B variants
    of a method are one kind: a scenario uses one or the other.
    """
    info = frame.drop_duplicates('label').set_index('label')
    kinds = {}
    for m in models:
        method, learner = info.loc[m, 'method'], info.loc[m, 'learner']
        kinds.setdefault((method, learner), set()).add(_variant(m, method))
    names = {}
    for (method, learner), variants in kinds.items():
        variants = sorted(v for v in variants if v)
        name = f'{method}-{"/".join(variants)}' if variants else method
        if learner != 'spec':
            name += f', {LEARNER_NAMES.get(learner, learner)}'
        names[(method, learner)] = name
    return names


def model_colors(frame, models):
    """A fixed color for each model kind (method x learner), never cycled.

    Keyword arguments:
    frame -- estimates from load_estimates
    models -- labels in plotting order, from model_order

    Returns:
    A dict label -> color. Each method x learner gets its own color, the same
    in every panel; the exposure and B variants of a method share it.
    """
    info = frame.drop_duplicates('label').set_index('label')
    kinds = list(model_kinds(frame, models))
    if len(kinds) > len(COLORS):
        raise ValueError(f'{len(kinds)} models but only {len(COLORS)} colors.')
    return {m: COLORS[kinds.index((info.loc[m, 'method'], info.loc[m, 'learner']))] for m in models}


def model_groups(frame, models):
    """Models split into rows when a panel would hold more than eight (MAX_MODELS_PER_PANEL).

    Keyword arguments:
    frame -- estimates from load_estimates
    models -- labels in plotting order

    Returns:
    A list of (group name, labels): one group with every model, or one group
    per method (e.g. TMLE and CVTMLE) when a scenario has more than eight
    models.
    """
    per_scenario = frame.groupby('scenario')['label'].nunique().max()
    if per_scenario <= MAX_MODELS_PER_PANEL:
        return [('', models)]
    method_of = frame.drop_duplicates('label').set_index('label')['method']
    methods = list(dict.fromkeys(method_of[m] for m in models))
    return [(method, [m for m in models if method_of[m] == method]) for method in methods]


def scenario_description(name):
    """A short plain-words description of a scenario, e.g. 'D2-IA' ->
    'nonlinear exposure, linear outcome; exposure and missing_confounders missing separately (I_A);
    nonlinear missingness'. Unknown names give ''."""
    if name in PAPER_SCENARIOS:
        return PAPER_SCENARIOS[name]
    match = re.fullmatch(r'(D[1-4])-(I|IA|IB)(?:-(.+))?', name)
    if match:
        family, structure, dial = match.groups()
        parts = [FAMILY_SHAPES[family], STRUCTURES[structure]]
        if structure != 'I':
            nonlinear = (family in ('D2', 'D4')) if dial not in ('nlmiss', 'linmiss') else dial == 'nlmiss'
            parts.append(f'{"nonlinear" if nonlinear else "linear"} missingness')
        if dial and dial.startswith('pos'):
            parts.append(f'positivity stress, exposure logit x {dial[3:]}')
        elif dial and dial.startswith('miss'):
            parts.append(f'about {dial[4:]}% of A missing')
        return '; '.join(parts)
    match = re.fullmatch(r'K10(t?)-(.+)', name)
    if match:
        tails, shape = match.groups()
        shape = {'interactions': 'interaction', 'riskscore': 'risk-score'}.get(shape, shape)
        return (f'ten {"heavy-tailed (t5) " if tails else ""}covariates, {shape} logits; '
                'exposure and missing_confounders missing together')
    return ''


def outcome_fit_note(scenario, spec):
    """'outcome model correct' or 'outcome model misspecified' for the
    main-effects spec, from the scenario's nonlinear_outcome metadata; '' for
    other specs or scenarios without that metadata."""
    if spec != 'main_effects' or scenario not in SCENARIOS:
        return ''
    nonlinear = SCENARIOS[scenario].meta.get('nonlinear_outcome')
    if nonlinear is None:
        return ''
    return f'outcome model {"misspecified" if nonlinear else "correct"}'


def _variants(models, method_of):
    """'A' or 'B' when every model in a panel is that variant, else ''."""
    letters = {_variant(m, method_of[m]) for m in models} - {''}
    return letters.pop() if len(letters) == 1 else ''


METHOD_TITLES = {'TMLE': 'TMLE-A/B', 'CVTMLE': 'CV-TMLE-A/B (cross-fitted)'}


def _limits(values, truth):
    """y-limits symmetric around the truth, covering each model's TRIM quantiles plus 5% (PAD).

    values is a list of 1-d arrays, at least one non-empty; when every
    plotted quantile equals the truth the limits are truth +/- 0.01.
    """
    lows, highs = zip(*(np.quantile(v, TRIM) for v in values if len(v)))
    half = max(np.max(np.abs(np.array(lows) - truth)), np.max(np.abs(np.array(highs) - truth)))
    half = PAD * half if half > 0 else .01
    return truth - half, truth + half


def _panel(ax, frame, scenario, truth, models, colors, title):
    """Draw one panel: a violin per model (in `models` order), its mean, and the truth.

    Keyword arguments:
    ax -- matplotlib Axes.
    frame -- estimates of this panel only (one scenario, spec and n).
    scenario -- the scenario name (unused in the drawing).
    truth -- the scenario's E(Y^a); the dashed line and the y-axis centre.
    models -- labels to show, one x position each; a model with no
        estimates shows 'n/a', one with a single estimate only its mean line.
    colors -- dict label -> color, from model_colors.
    title -- the panel's title (may hold line breaks).
    """
    values = [frame.loc[frame['label'] == m, 'estimate'].to_numpy() for m in models]
    positions = [i for i, v in enumerate(values) if len(v) > 1]
    if positions:
        parts = ax.violinplot([values[i] for i in positions], positions=positions, widths=.8,
                              showextrema=False)
        for body, i in zip(parts['bodies'], positions):
            body.set_facecolor(colors[models[i]])
            body.set_edgecolor(colors[models[i]])
            body.set_alpha(.55)
            body.set_linewidth(1)
    for i, v in enumerate(values):
        if not len(v):
            ax.text(i, truth, 'n/a', ha='center', va='center', fontsize=8, color=SECONDARY)
            continue
        ax.plot([i - .18, i + .18], [v.mean()] * 2, color=TEXT, linewidth=1.6, zorder=4)
    ax.axhline(truth, color=TEXT, linestyle='--', linewidth=1, zorder=2)
    ax.text(1.0, truth, ' truth', transform=ax.get_yaxis_transform(),
            ha='left', va='center', fontsize=8, color=TEXT, clip_on=False)
    if any(len(v) for v in values):
        ax.set_ylim(*_limits(values, truth))
    ax.set_xlim(-.6, len(models) - .4)
    ax.set_xticks([])                     # the figure's legend names the models
    ax.set_title(title, fontsize=9.5, color=TEXT, loc='left')
    ax.tick_params(axis='y', labelsize=8, colors=SECONDARY)
    ax.tick_params(axis='x', length=0)
    ax.grid(axis='y', color=GRID, linewidth=.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(SECONDARY)


def _run_info(run_dir):
    """(study, a, n, reps) of a run folder, from settings.json and raw.csv.

    study comes from settings.json, else raw.csv's study column, else the
    folder name; a from settings' estimand_a (default 1); n is the sample
    size as an int, or None when raw.csv holds several (or none); reps is
    the number of distinct rep values.
    """
    raw = pd.read_csv(Path(run_dir) / 'raw.csv', usecols=lambda c: c in ('study', 'rep', 'n'))
    settings_path = Path(run_dir) / 'settings.json'
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    study = settings.get('study') or (raw['study'].iloc[0] if 'study' in raw else Path(run_dir).name)
    sizes = raw['n'].unique() if 'n' in raw else []
    n = int(sizes[0]) if len(sizes) == 1 else None
    return study, settings.get('estimand_a', 1), n, raw['rep'].nunique()


def violin_plots(run_dir, out_dir=None, ncols=3):
    """Write one violin-plot figure per spec for a run folder.

    Keyword arguments:
    run_dir -- a run folder containing raw.csv
    out_dir -- where to write the PNGs, created if needed (default: run_dir)
    ncols -- panels (scenarios) per row, at most; ignored for a run with
        several sample sizes (default 3)

    Returns:
    A list of the PNG paths written, one per spec (violins_<spec>.png). When
    the run compares learners within more than one method (e.g. TMLE and
    CVTMLE), one per spec and method (violins_<spec>_<method>.png). A run
    with several sample sizes gets size_plots' figures instead.
    """
    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    full = load_estimates(run_dir)
    if full['n'].nunique() > 1:
        return size_plots(run_dir, out_dir)
    learners_per_method = full.groupby('method')['learner'].nunique()
    if full['method'].nunique() > 1 and learners_per_method.max() > 1:
        # learner comparisons: one figure per method, colors follow the learner
        parts = [(method, full[full['method'] == method]) for method in dict.fromkeys(full['method'])]
    else:
        parts = [('', full)]
    written = []
    for method, frame in parts:
        written += _violin_figures(frame, run_dir, out_dir, ncols, method)
    return written


def _violin_figures(frame, run_dir, out_dir, ncols, method):
    """The figures of violin_plots for one set of models (one per spec).

    Keyword arguments:
    frame -- estimates from load_estimates, possibly one method's rows only.
    run_dir -- the run folder (for _run_info).
    out_dir -- where to write the PNGs.
    ncols -- panels per row, at most.
    method -- '' for every method together, or the method shown, which goes
        in the file names and the subtitle.

    Returns:
    list of the PNG paths written.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    models = model_order(frame)
    colors = model_colors(frame, models)
    kinds = model_kinds(frame, models)
    groups = model_groups(frame, models)
    method_of = frame.drop_duplicates('label').set_index('label')['method']
    scenarios = list(dict.fromkeys(frame['scenario']))
    truths = {s: scenario_truth(s) for s in scenarios}
    ncols = min(ncols, len(scenarios))
    in_scenario = {s: set(frame.loc[frame['scenario'] == s, 'label']) for s in scenarios}
    most = max(len([m for m in g if m in in_scenario[s]]) for _, g in groups for s in scenarios)
    width_per_panel = max(4.2, .75 * most + 1.6)
    study, target_exposure, n, reps = _run_info(run_dir)
    estimand = f'$E[Y^{{a={target_exposure}}}]$'
    estimand_text = f'E[Y^(a={target_exposure})]'
    handles = [Patch(facecolor=COLORS[i], edgecolor=COLORS[i], alpha=.55, label=name)
               for i, name in enumerate(kinds.values())]
    handles += [Line2D([], [], color=TEXT, linestyle='--', linewidth=1, label='truth'),
                Line2D([], [], color=TEXT, linewidth=1.6, label='mean')]
    written = []
    for spec in dict.fromkeys(frame['spec']):
        sub = frame[frame['spec'] == spec]
        chunks = [scenarios[i:i + ncols] for i in range(0, len(scenarios), ncols)]
        nrows = len(chunks) * len(groups)
        fig, axes = plt.subplots(nrows, ncols, figsize=(width_per_panel * ncols, 3.5 * nrows + 1.1),
                                 squeeze=False, facecolor='white')
        for c, chunk in enumerate(chunks):
            for g, (group, labels) in enumerate(groups):
                row = c * len(groups) + g
                for j in range(ncols):
                    ax = axes[row, j]
                    if j >= len(chunk):
                        ax.set_visible(False)
                        continue
                    scenario = chunk[j]
                    shown = [m for m in labels if m in in_scenario[scenario]]
                    variant = _variants(shown, method_of)
                    head = '   '.join(x for x in (
                        f'{scenario}{f" ({group})" if group else ""}',
                        f'truth = {truths[scenario]:.4f}',
                        f'{variant} estimators' if variant else '') if x)
                    wrap = int(width_per_panel * 11.5)      # characters per line at 9pt
                    description, note = scenario_description(scenario), outcome_fit_note(
                        scenario, spec
                    )
                    description = f'{description} ({note})' if note else description
                    title = '\n'.join([head] + textwrap.wrap(description, wrap))
                    _panel(ax, sub[sub['scenario'] == scenario], scenario, truths[scenario],
                           shown, colors, title.rstrip())
                    if j == 0:
                        ax.set_ylabel(f'Estimate of {estimand}', fontsize=9, color=TEXT)
        size = '' if n is None else f' (n = {n:,})'
        height = fig.get_figheight()
        entry = max(.075 * len(h.get_label()) + .55 for h in handles)    # inches per legend column
        legend_cols = max(1, min(len(handles), int(.95 * fig.get_figwidth() // entry)))
        legend_cols = -(-len(handles) // -(-len(handles) // legend_cols))   # balance the rows
        legend_rows = -(-len(handles) // legend_cols)
        top = 0.62 + 0.24 * legend_rows  # inches for the two-line suptitle and the legend
        fig.tight_layout(rect=(0, 0, 1, 1 - top / height), h_pad=1.2)
        # suptitle and legend after the layout, so tight_layout does not reserve room for them twice
        fig.suptitle(f'{STUDY_NAMES.get(study, study)}: estimates of {estimand_text} over {reps:,} '
                     f'simulated datasets{size}\n{SPEC_NAMES.get(spec, spec)}'
                     f'{f"; {METHOD_TITLES.get(method, method)} only" if method else ""}',
                     fontsize=12, color=TEXT, y=1 - .08 / height, va='top')
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, 1 - .62 / height),
                   ncol=legend_cols, frameon=False, fontsize=9, handlelength=1.6, columnspacing=1.6)
        path = out_dir / f'violins_{spec}{f"_{method}" if method else ""}.png'
        fig.savefig(path, dpi=150, facecolor='white')
        plt.close(fig)
        written.append(path)
    return written


def size_plots(run_dir, out_dir=None):
    """Write violin plots that put the sample sizes of a run side by side.

    Keyword arguments:
    run_dir -- a run folder whose raw.csv holds several sample sizes
    out_dir -- where to write the PNGs, created if needed (default: run_dir)

    Returns:
    A list of the PNG paths written: violins_by_n_<spec>.png, or
    violins_by_n_<spec>_<method>.png when learners are compared within more
    than one method. Each figure has one row per scenario and one column per
    n (smallest first); every panel has its own y-axis, centred on the truth.
    """
    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir else run_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    full = load_estimates(run_dir)
    learners_per_method = full.groupby('method')['learner'].nunique()
    if full['method'].nunique() > 1 and learners_per_method.max() > 1:
        parts = [(method, full[full['method'] == method]) for method in dict.fromkeys(full['method'])]
    else:
        parts = [('', full)]
    written = []
    for method, frame in parts:
        written += _size_figures(frame, run_dir, out_dir, method)
    return written


def _size_figures(frame, run_dir, out_dir, method):
    """The figures of size_plots for one set of models (one per spec).

    Keyword arguments:
    frame -- estimates from load_estimates, possibly one method's rows only.
    run_dir -- the run folder (for _run_info).
    out_dir -- where to write the PNGs.
    method -- '' for every method together, or the method shown, which goes
        in the file names and the subtitle.

    Returns:
    list of the PNG paths written.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    models = model_order(frame)
    colors = model_colors(frame, models)
    kinds = model_kinds(frame, models)
    method_of = frame.drop_duplicates('label').set_index('label')['method']
    scenarios = list(dict.fromkeys(frame['scenario']))
    sizes = sorted(frame['n'].unique())
    truths = {s: scenario_truth(s) for s in scenarios}
    width_per_panel = max(3.2, .6 * len(models) + 1.2)
    study, target_exposure, _, reps = _run_info(run_dir)
    estimand = f'$E[Y^{{a={target_exposure}}}]$'
    handles = [Patch(facecolor=COLORS[i], edgecolor=COLORS[i], alpha=.55, label=name)
               for i, name in enumerate(kinds.values())]
    handles += [Line2D([], [], color=TEXT, linestyle='--', linewidth=1, label='truth'),
                Line2D([], [], color=TEXT, linewidth=1.6, label='mean')]
    written = []
    for spec in dict.fromkeys(frame['spec']):
        sub = frame[frame['spec'] == spec]
        nrows, ncols = len(scenarios), len(sizes)
        width = max(width_per_panel * ncols, 13)  # room for the title when there are few columns
        fig, axes = plt.subplots(nrows, ncols, figsize=(width, 3.3 * nrows + 1.6),
                                 squeeze=False, facecolor='white')
        for i, scenario in enumerate(scenarios):
            here = sub[sub['scenario'] == scenario]
            shown = [m for m in models if m in set(here['label'])]
            variant = _variants(shown, method_of)
            for j, n in enumerate(sizes):
                head = '   '.join(x for x in (f'{scenario}', f'n = {n:,}',
                                              f'{variant} estimators' if variant else '') if x)
                title = head
                if j == 0:
                    description, note = scenario_description(scenario), outcome_fit_note(
                        scenario, spec
                    )
                    description = f'{description} ({note})' if note else description
                    title = '\n'.join([f'{head}   truth = {truths[scenario]:.4f}']
                                      + textwrap.wrap(description, int(width_per_panel * 11.5)))
                _panel(axes[i, j], here[here['n'] == n], scenario, truths[scenario], shown, colors,
                       title)
                if j == 0:
                    axes[i, j].set_ylabel(f'Estimate of {estimand}', fontsize=9, color=TEXT)
        height = fig.get_figheight()
        entry = max(.075 * len(h.get_label()) + .55 for h in handles)
        legend_cols = max(1, min(len(handles), int(.95 * fig.get_figwidth() // entry)))
        legend_cols = -(-len(handles) // -(-len(handles) // legend_cols))
        legend_rows = -(-len(handles) // legend_cols)
        top = .62 + .24 * legend_rows
        fig.tight_layout(rect=(0, 0, 1, 1 - top / height), h_pad=1.2)
        fig.suptitle(f'{STUDY_NAMES.get(study, study)}: estimates of E[Y^(a={target_exposure})] over {reps:,} '
                     f'simulated datasets per n (each panel has its own scale)\n'
                     f'{SPEC_NAMES.get(spec, spec)}'
                     f'{f"; {METHOD_TITLES.get(method, method)} only" if method else ""}',
                     fontsize=12, color=TEXT, y=1 - .08 / height, va='top')
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, 1 - .62 / height),
                   ncol=legend_cols, frameon=False, fontsize=9, handlelength=1.6, columnspacing=1.6)
        path = out_dir / f'violins_by_n_{spec}{f"_{method}" if method else ""}.png'
        fig.savefig(path, dpi=150, facecolor='white')
        plt.close(fig)
        written.append(path)
    return written


def main(argv=None):
    """Write the violin plots of each run folder named in argv (default sys.argv; none: every run under results/)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('run_dirs', nargs='*', help='run folders (default: every results/*/ with a raw.csv)')
    args = parser.parse_args(argv)
    run_dirs = args.run_dirs or sorted(str(p.parent) for p in (HERE / 'results').rglob('raw.csv'))
    for run_dir in run_dirs:
        written = violin_plots(run_dir)
        print(f'{run_dir}: ' + ', '.join(p.name for p in written))

if __name__ == '__main__':
    main()
