"""PNG diagnostics for the frozen low-speed supplement."""
import json

import numpy as np

from .data import ROOT, SPEEDS
from .low_speed_analysis import REL_J, STUDIES, csv_rows

MODELS = dict(zip(STUDIES, ('OLS', 'Ridge', 'MLP', 'CNN-Deep', 'CNN-LSTM')))
CONDITIONS = {'slow': 'Slow-only', 'mixed': 'Full mixed', 'mixed_matched_slow': 'Matched mixed'}


def render(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    directory = ROOT/'docs/report/figures'/f'ultra_low_speed_{run.name}'
    directory.mkdir(parents=True, exist_ok=True)
    tags = [r for r in csv_rows(run/'window_states.csv') if float(r['radius']) == .2]
    subject = min(r['subject'] for r in tags)
    coverage = csv_rows(run/'state_coverage.csv')
    fig, axes = plt.subplots(3, 1, figsize=(11, 6.5), layout='constrained')
    colors = {'turn_low': '#c05028', 'straight_low': '#2475ab',
              'sustained_low': '#197251', 'uncertain_low': '#757575'}
    labels = {'turn_low': 'Turning low', 'straight_low': 'Non-turning low',
              'sustained_low': 'Sustained low', 'uncertain_low': 'Uncertain low'}
    for ax, speed in zip(axes, SPEEDS):
        rows = [r for r in tags if r['subject'] == subject and r['trial'] == speed]
        time = np.array([float(r['timestamp']) for r in rows])
        t, y = time-time[0], np.array([float(r['y_true']) for r in rows])
        ax.plot(t, y, color='.25', lw=.85)
        source = next(r for r in coverage if r['subject'] == subject and r['trial'] == speed
                      and r['state'] == 'low' and float(r['radius']) == .2)
        for pivot in json.loads(source['turn_times']):
            ax.axvline(pivot-time[0], color='.55', ls=':', lw=.65)
        for state, color in colors.items():
            select = np.array([r[state] == 'True' for r in rows])
            ax.scatter(t[select], y[select], c=color, s=8, zorder=3)
        ax.axhline(0, color='.65', lw=.55)
        ax.set(ylabel='Velocity (rad/s)', title=f'{subject} | {speed.title()} test')
    axes[-1].set_xlabel('Time since first test prediction (s)')
    axes[0].legend([Line2D([], [], marker='o', ls='', color=c, markersize=4) for c in colors.values()],
                   list(labels.values()), ncol=4, fontsize=8, loc='upper right')
    fig.savefig(directory/'reversal_masks.png', dpi=145)
    plt.close(fig)

    values = [r for r in csv_rows(run/'subject_metrics.csv') if r['scope'] == 'slow' and float(r['radius']) == .2]
    lookup = {(r['model'], r['subject'], r['condition'], r['group']): r for r in values}
    subjects = sorted({r['subject'] for r in values})
    metrics = ('rmse', REL_J)
    group_names = ('near_stationary', 'low', 'medium', 'high')
    fig, axes = plt.subplots(2, 5, figsize=(15, 6), layout='constrained', sharex=True)
    palette = ('#355b83', '#bb5f26', '#41734f')
    for column, (model, label) in enumerate(MODELS.items()):
        for ax, metric in zip(axes[:, column], metrics):
            for (condition, condition_label), color in zip(CONDITIONS.items(), palette):
                means = []
                for group in group_names:
                    rows = [lookup[model, s, condition, group] for s in subjects]
                    samples = [float(r[metric]) for r in rows if r[metric] and int(float(r['sample_count'])) >= 20
                               and (metric != REL_J or int(float(r['adjacent_pair_count'])) >= 10)]
                    means.append(np.mean(samples) if samples else np.nan)
                ax.plot(range(4), means, 'o-', lw=1.15, ms=3, color=color, label=condition_label)
            ax.set_xticks(range(4), ['Rest', 'Low', 'Mid', 'High'])
        axes[0, column].set_title(label)
    axes[0, 0].set_ylabel('RMSE (rad/s)')
    axes[1, 0].set_ylabel('Relative error difference RMS')
    axes[0, -1].legend(fontsize=7)
    fig.savefig(directory/'slow_trial_error_by_speed.png', dpi=145)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4), layout='constrained')
    for ax, metric in zip(axes, metrics):
        for j, (group, color) in enumerate(zip(('low', 'medium'), ('#bb5f26', '#355b83'))):
            means = []
            for model in MODELS:
                differences = []
                for subject in subjects:
                    m, s = (lookup[model, subject, condition, group] for condition in ('mixed', 'slow'))
                    if (m[metric] and s[metric] and int(float(m['sample_count'])) >= 20
                            and (metric != REL_J or int(float(m['adjacent_pair_count'])) >= 10)):
                        differences.append(float(m[metric])-float(s[metric]))
                means.append(np.mean(differences) if differences else np.nan)
            x = np.arange(len(MODELS)) + (j-.5)*.34
            ax.bar(x, means, width=.32, label=group.title(), color=color)
        ax.axhline(0, color='.4', lw=.7)
        ax.set_xticks(range(len(MODELS)), list(MODELS.values()), rotation=15)
        ax.set_ylabel('Mixed minus slow-only')
        ax.legend()
    axes[0].set_title('RMSE (rad/s)')
    axes[1].set_title('Relative error difference RMS')
    fig.savefig(directory/'slow_trial_mixed_loss.png', dpi=145)
    plt.close(fig)
    return directory
