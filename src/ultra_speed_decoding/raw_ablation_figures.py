"""PNG summaries for the paired ULTra input ablation."""
import numpy as np
import matplotlib.pyplot as plt

from .data import SPEEDS
from .evaluation import BINS
from .low_speed_analysis import REL_J


def render(run, subject, seed, predictions, history, h1, h2, differences, candidate='Raw'):
    directory = run/'figures'
    directory.mkdir()

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(directory/f'{name}.png', dpi=160)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for model in ('TD', candidate):
        ax.plot(SPEEDS, [np.mean([r[f'{model}_mixed_loss'] for r in h1 if r['test_speed'] == s])
                        for s in SPEEDS], 'o-', label=model)
    ax.axhline(0, color='0.5', linewidth=1)
    reference = 'TD single' if candidate == 'SC' else 'single'
    ax.set_ylabel(f'Mixed − {reference} RMSE (rad/s)')
    ax.legend()
    save(fig, 'h1_by_trial_speed')

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for metric, ax, label in zip(('nrmse', REL_J), axes, ('NRMSE', 'Relative error difference RMS')):
        for model in ('TD', candidate):
            values = [[r[f'{model}_{metric}'] for r in h2 if r['speed_bin'] == b
                       and r[f'{model}_{metric}'] is not None] for b in BINS[1:]]
            ax.plot(BINS[1:], [np.mean(v) if v else np.nan for v in values], 'o-', label=model)
        ax.set_ylabel(label)
        ax.legend()
    save(fig, 'h2_by_instantaneous_speed')

    fig, axes = plt.subplots(1, 3, figsize=(11, 4))
    primary = 'SC_primary' if candidate == 'SC' else 'F2'
    for ax, metric in zip(axes, ('rmse', 'nrmse', REL_J)):
        rows = [r for r in differences if r['family'] == primary and r['metric'] == metric]
        ax.scatter([r['subject'] for r in rows], [r['difference'] for r in rows], s=17)
        ax.tick_params(axis='x', rotation=75)
        ax.axhline(0, color='0.5', linewidth=1)
        ax.set_title({'rmse': 'Slow mixed loss', 'nrmse': 'Low NRMSE',
                      REL_J: 'Low relative error variation'}[metric])
    axes[0].set_ylabel(f'TD − {candidate}')
    save(fig, 'paired_primary_differences')

    comparison = [r for r in predictions if r['subject'] == subject and r['condition'] == 'mixed'
                  and r['seed'] == seed and r['test_speed'] == 'slow']
    fig, (ax, error) = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    for model in ('TD', candidate):
        rows = [r for r in comparison if r['model'] == model]
        t, actual, predicted = (np.asarray([r[k] for r in rows])
                                for k in ('time_seconds', 'actual_rad_s', 'predicted_rad_s'))
        if model == 'TD':
            ax.plot(t, actual, label='Actual', color='black')
        ax.plot(t, predicted, label=model)
        error.plot(t, predicted-actual, label=model)
    ax.set(ylabel='Velocity (rad/s)', title=f'{subject} / Mixed → Slow / seed {seed}')
    error.set(xlabel='Time (s)', ylabel='Error (rad/s)')
    ax.legend()
    save(fig, 'representative_predictions')

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for model in ('TD', candidate):
        rows = [r for r in history if r['subject'] == subject and r['condition'] == 'mixed'
                and r['seed'] == seed and r['model'] == model]
        if not rows:
            continue
        for ax, field, label in zip(axes, ('training', 'validation'), ('Training MSE', 'Validation MSE')):
            ax.plot([r['step'] for r in rows], [r[f'{field}_mse_rad_s_squared'] for r in rows], label=model)
            ax.set_ylabel(label)
            ax.legend()
    axes[-1].set_xlabel('Update')
    save(fig, 'representative_training')
