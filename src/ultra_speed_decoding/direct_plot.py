"""Within-participant GTCA-Net RMSE changes in the direct rad/s experiment."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from .cohort import SUBJECTS
from .data import SPEEDS
from .gtca_ablation_evaluation import BOOTSTRAP, bootstrap_interval


def paired_figure(direct, previous):
    """One horizontal axis for all six paired contrasts, equal weight per participant."""
    changes = np.asarray(direct)[..., 0] - np.asarray(previous)[..., 0]
    if changes.shape != (len(SUBJECTS), 4, 3) or not np.isfinite(changes).all():
        raise ValueError('Expected a complete participant-by-condition-by-speed RMSE matrix')
    ink, grey, teal = '#182D40', '#50647A', '#006F68'
    fig = Figure(figsize=(183/25.4, 96/25.4), facecolor='white')
    ax = fig.subplots()
    fig.subplots_adjust(left=.132, right=.966, top=.821, bottom=.182)
    ax.spines[['left', 'top', 'right']].set_visible(False)
    ax.spines['bottom'].set_color('#A4B2BE')
    ax.tick_params(axis='x', labelcolor=ink, color='#A4B2BE', length=3, pad=4)
    ax.tick_params(axis='y', labelcolor=ink, length=0, pad=10)
    ax.set_yticks([2, 1, 0], [s.capitalize() for s in SPEEDS], fontweight='bold')
    ax.set_ylim(-.51, 2.51)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlabel('Change in test RMSE (rad/s), direct minus scaled', labelpad=6, color=ink)
    ax.axvline(0, lw=.9, ls=(0, (3, 2)), color='#798795', zorder=1)
    for y in (.5, 1.5):
        ax.axhline(y, color='#DFE6EB', lw=.65, zorder=0)
    # Small vertical offsets keep nearby individual values legible without shifting RMSE.
    styles = [('Single speed', grey, 's'), ('Mixed speeds', teal, 'D')]
    for i in range(3):
        for j, (_, colour, symbol) in enumerate(styles):
            delta = changes[:, i if j == 0 else -1, i]
            row = 2 - i + (.215 if j == 0 else -.205)
            low, high = bootstrap_interval(delta, BOOTSTRAP)
            positions = row + .083 + np.array([0, .068, -.068] * 4)
            ax.scatter(np.sort(delta), positions, color=colour, s=12, alpha=.50,
                       edgecolors='none', zorder=2)
            ax.plot([low, high], [row-.085]*2, color=colour, lw=1.6, solid_capstyle='round')
            ax.plot(delta.mean(), row-.085, symbol, color=colour, ms=5.3,
                    markeredgecolor='white', markeredgewidth=.6, zorder=4)
    ax.margins(x=.062)
    fig.text(.035, .918, 'GTCA-Net', fontsize=12, weight='bold', color=ink, va='center')
    handles = [Line2D([], [], marker=m, color=c, lw=1.6, ms=5.3, label=l)
               for l,c,m in styles]
    handles.append(Line2D([], [], marker='o', color=grey, alpha=.55, lw=0,
                          ms=4, label='Participant'))
    fig.legend(handles=handles, ncol=3, loc='center right', bbox_to_anchor=(.974, .918),
               frameon=False, handlelength=1.8, handletextpad=.65, columnspacing=1.8,
               fontsize=9, labelcolor=ink)
    return fig


def plot_gtca(run, output_path, *, direct=None, previous=None):
    if direct is None or previous is None:
        from .direct_report import _load
        *_, new, old = _load(Path(run), True)
        direct, previous = new['GTCA-Net'], old['GTCA-Net']
    target = Path(output_path)
    if target.suffix.lower() != '.png':
        raise ValueError('Report graphics must use the PNG format')
    target.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'pdf.fonttype': 42, 'svg.fonttype': 'none', 'font.size': 9,
                         'axes.linewidth': .75}):
        fig = paired_figure(direct, previous)
        with target.open('xb') as stream:
            fig.savefig(stream, format='png', dpi=600)
    return target
