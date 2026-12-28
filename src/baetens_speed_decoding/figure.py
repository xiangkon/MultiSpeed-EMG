"""Mixed versus matched single-speed RMSE and paired speed contrasts."""

from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np

from src.k2muse_speed_decoding.evaluation import _interval
from .analysis import NAMES, SPEEDS


STYLE = {
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'axes.linewidth': .6, 'axes.edgecolor': '#566473',
    'text.color': '#192736', 'axes.labelcolor': '#192736', 'xtick.color': '#435363',
    'ytick.color': '#192736', 'pdf.fonttype': 42, 'svg.fonttype': 'none',
}
COLORS = ('#C6531A', '#315EA9', '#05796C')
MARKERS = ('o', 's', '^')


def _estimates(a):
    # Ratios are recomputed for each paired draw of subjects. Contrast
    # intervals come from paired differences, not from marginal CI endpoints.
    rates = np.array([[(*_interval(a.mixed[:, m, i], a.draws, a.single[:, m, i]),
                        a.group[m, i]) for i in range(len(SPEEDS))]
                      for m in range(len(NAMES))])
    yield rates
    for scale in ('group', 'absolute'):
        yield np.array([[(*v['ci'], v['mean']) for v in model[scale][1:]] for model in a.slow])


@mpl.rc_context(STYLE)
def figure(a):
    """Build a fixed-size Matplotlib figure, with all labels in English."""
    fig = Figure(figsize=(183/25.4, 78/25.4), dpi=600, facecolor='white')
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=.097, right=.978, bottom=.165, top=.79, wspace=.14)
    titles = ('Change in group RMSE', 'Relative change contrast', 'Absolute change contrast')
    units = ('Mixed vs single (%)', 'Slow minus other speed (pp)', 'Slow minus other speed (rad/s)')
    centers = np.arange(len(NAMES))[::-1]
    for k, (ax, values) in enumerate(zip(axes, _estimates(a))):
        ax.set_ylim(-.5, len(NAMES)-.5)
        ax.set_yticks(centers, NAMES)
        ax.tick_params(axis='y', length=0, pad=5)
        ax.tick_params(axis='x', length=2.4, width=.6, pad=3)
        ax.spines[['top', 'left', 'right']].set_visible(False)
        ax.set_xlabel(units[k], labelpad=4)
        ax.text(0, 1.22, 'abc'[k], transform=ax.transAxes, ha='left', va='center',
                fontsize=8, fontweight='bold')
        ax.text(.5, 1.22, titles[k], transform=ax.transAxes, ha='center', va='center',
                fontsize=7.5, fontweight='bold')
        for y in centers[:-1] - .5:
            ax.axhline(y, lw=.45, color='#D9E0E6', zorder=0)
        ax.axvline(0, lw=.7, color='#5F6E7D', zorder=0)
        if k == 0:
            ax.axvline(10, lw=.65, ls=(0, (2, 2)), color='#7C8791', zorder=0)
        # Plot endpoints directly, including any asymmetric percentile intervals.
        series = range(3) if k == 0 else (1, 2)
        offsets = (.24, 0, -.24) if k == 0 else (.15, -.15)
        handles = []
        for j, col in enumerate(series):
            lo, hi, estimate = values[:, j].T
            y = centers + offsets[j]
            ax.hlines(y, lo, hi, color=COLORS[col], lw=1.1)
            handle, = ax.plot(estimate, y, ls='none', marker=MARKERS[col], ms=4.1,
                              mec='white', mew=.4, color=COLORS[col])
            handles.append(handle)
        low, high = min(0, values.min()), max(10 if k == 0 else 0, values.max())
        pad = .075 * (high - low or 1)
        ax.set_xlim(low-pad, high+pad)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        if k != 2:
            labels = ('Slow', 'Normal', 'Fast') if k == 0 else ('Slow − normal', 'Slow − fast')
            ax.legend(handles, labels, ncol=len(labels), loc='center',
                      bbox_to_anchor=(.5 if k == 0 else 1.07, 1.09),
                      handlelength=1, handletextpad=.32, columnspacing=1, frameon=False)
    fig.canvas.draw()
    return fig


@mpl.rc_context(STYLE)
def render_png(a, folder, *, audit=False):
    """Only the PNG is published. Optional QA files belong in a temporary directory."""
    folder = Path(folder)
    fig = figure(a)
    if audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(
            fig, json_out=folder/'alignment.json', require_panel_labels=True,
            tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
        fig.savefig(folder/'plot.pdf')
        fig.savefig(folder/'plot.svg')
    fig.savefig(folder/'plot.png', dpi=600)
    return folder/'plot.png'
