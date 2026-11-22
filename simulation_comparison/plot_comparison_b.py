"""Plot saved TMLE-B simulation summaries without refitting any models."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent / 'results' / 'tmle_b'


def baseline_plot():
    summary = pd.read_csv(RESULTS / 'summary.csv')
    scenarios = ['correct', 'misspecified_outcome', 'misspecified_exposure']
    labels = ['Correct models', 'Misspecified\noutcome', 'Misspecified\nexposure']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    x = np.arange(len(scenarios))
    for ax, metric, title in zip(axes, ['bias_x100', 'empirical_se_x100'],
                               ['Bias × 100', 'Empirical standard error × 100']):
        for offset, implementation, color in [(-.16, 'R', '#55738b'), (.16, 'Python', '#2d9478')]:
            part = summary[summary.implementation == implementation].set_index('scenario').loc[scenarios]
            ax.bar(x + offset, part[metric], width=.28, label=implementation, color=color)
        paper = summary[summary.implementation == 'R'].set_index('scenario').loc[scenarios]
        paper_metric = 'paper_bias_x100' if metric == 'bias_x100' else 'paper_se_x100'
        ax.scatter(x, paper[paper_metric], marker='D', color='#252b31', s=26,
                   label='Paper (rounded)', zorder=4)
        ax.set_xticks(x, labels)
        ax.set_title(title)
        ax.axhline(0, color='#aaaaaa', linewidth=.7)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle('TMLE-B: original-model reproduction', fontsize=14)
    fig.text(.5, .015, '1,000 replications · n = 2,500 · identical saved R datasets', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, .94))
    fig.savefig(RESULTS / 'baseline_comparison.png', dpi=180)
    plt.close(fig)


def neural_plot(replications):
    folder = RESULTS / f'neural_{replications}'
    summary = pd.read_csv(folder / 'summary.csv').set_index('configuration')
    configs = ['original_logistic', 'neural_pi_logistic_outcomes', 'neural_pi_neural_outcomes']
    part = summary.loc[configs]
    labels = ['Paper models', 'Neural probabilities\npaper outcomes', 'Neural probabilities\nneural outcomes']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    colors = ['#55738b', '#2d9478', '#c68b42']
    for ax, metric, title in zip(axes, ['bias_x100', 'empirical_se_x100'],
                               ['Bias × 100 (whiskers: one Monte Carlo SE)', 'Empirical standard error × 100']):
        kwargs = {'yerr': part.bias_mcse_x100, 'capsize': 4} if metric == 'bias_x100' else {}
        ax.bar(np.arange(3), part[metric], color=colors, width=.6, **kwargs)
        ax.set_xticks(np.arange(3), labels)
        ax.set_title(title, fontsize=10)
        ax.axhline(0, color='#aaaaaa', linewidth=.7)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle('TMLE-B: matched neural-network pilot', fontsize=14)
    fig.text(.5, .015, f'{replications} matched replications · n = 2,500 · no cross-fitting or bootstrap coverage',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, .94))
    fig.savefig(folder / 'comparison.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-only', action='store_true')
    parser.add_argument('--neural-replications', type=int, default=100)
    args = parser.parse_args()
    baseline_plot()
    if not args.baseline_only:
        neural_plot(args.neural_replications)
