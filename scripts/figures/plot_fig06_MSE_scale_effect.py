"""Illustrative peak errors for two prescribed speeds. Requires NumPy and Matplotlib."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

try:
    from plot_style import STYLE
except ModuleNotFoundError:
    STYLE = {"font.family": "sans-serif",
             "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]}

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent if HERE.parts[-2:] == ("scripts", "figures") else HERE
STEM = "Fig06_MSE_scale_effect"
SIZE, SPLIT = (12.6, 5.55), .56
TITLE_Y, SUB_Y, FOOT_Y = .939, .837, .052
LEFT, RIGHT = (.074, .153, SPLIT-.106, .611), (SPLIT+.015, .097, 1-SPLIT-.03, .681)
BLUE, ORANGE = "#206AAA", "#CC6019"
INK, TEXT, GRID = "#182F47", "#496076", "#D8E1EA"
LW, DASH, ALPHA = 2.25, (0, (4.4, 2.5)), .15
TITLE, AXIS, TICK, LEGEND = 16.5, 13.5, 12.5, 11.2
ERROR, VALUE, RATIO, FOOT = 13.5, 14, 16.5, 13
TRUE, PRED = np.array([1., 5.]), np.array([.8, 4.])
PEAK_X, SLOW_TAILS = 50, (1.68, .29)
ARROW_WIDTH, ARROW_SIZE = 1.25, 12
SLOW_LABEL, FAST_LABEL = (50, 1.95), (71, 5.02)
LEADER = [(51, 4.5), (55, 4.5), (63, 5.02), (69, 5.02)]
CENTERS, BOTTOM, CELL = (1.45, 6.62), 0., 1.
GRID_WIDTH, BRACKET, DROP = 1.15, 6.23, .27
BOX = dict(fc="white", ec="none", pad=1.4)


def calculate():
    x = np.linspace(0, 100, 1001)
    base = np.sin(np.pi*x/100)**2
    base[[0, -1]] = 0
    curves = np.stack([TRUE, PRED], axis=1)[:, :, None]*base
    peak = base.argmax()
    np.testing.assert_allclose(x[peak], PEAK_X)
    np.testing.assert_allclose(curves[:, 1], .8*curves[:, 0])
    actual, predicted = curves[:, :, peak].T
    error = abs(actual-predicted)
    relative = error/actual
    squared = error**2
    ratios = np.array([error[1]/error[0], squared[1]/squared[0]])
    np.testing.assert_allclose([error, relative, squared, ratios],
                               [[.2, 1.], [.2, .2], [.04, 1.], [5., 25.]])
    return x, curves, error, relative, squared, ratios


def plot_curves(ax, x, curves, error, relative):
    ax.set(xlim=(0, 100), ylim=(0, 5.55), xticks=range(0, 101, 20), yticks=range(6))
    ax.set_xlabel("Movement progress (%)", labelpad=7)
    ax.set_ylabel("Angular velocity (rad/s)", labelpad=8)
    ax.grid(axis="y", color=GRID, lw=.75)
    for name, color, (actual, predicted) in zip(("Slow", "Fast"), (BLUE, ORANGE), curves):
        ax.fill_between(x, predicted, actual, color=color, alpha=ALPHA, lw=0)
        ax.plot(x, actual, color=color, lw=LW, label=f"{name} · True")
        ax.plot(x, predicted, color=color, lw=LW, ls=DASH, label=f"{name} · Predicted")
    ax.legend(ncol=4, loc="center", bbox_to_anchor=((LEFT[0]+LEFT[2]/2), SUB_Y),
              bbox_transform=ax.figure.transFigure, frameon=False, fontsize=LEGEND,
              handlelength=2.35, handletextpad=.48, columnspacing=1.05, borderpad=0)

    def arrow(start, end, style):
        ax.annotate("", xy=(PEAK_X, end), xytext=(PEAK_X, start),
                    arrowprops=dict(arrowstyle=style, color=INK, lw=ARROW_WIDTH,
                                    mutation_scale=ARROW_SIZE, shrinkA=0, shrinkB=0))

    arrow(PRED[1], TRUE[1], "<|-|>")
    arrow(SLOW_TAILS[0], TRUE[0], "-|>")
    arrow(SLOW_TAILS[1], PRED[0], "-|>")
    ax.plot(*zip(*LEADER), color=INK, lw=.95, zorder=1.8)
    for i, (position, color, align) in enumerate([(SLOW_LABEL, BLUE, "center"),
                                                  (FAST_LABEL, ORANGE, "left")]):
        ax.text(*position, f"{error[i]:.1f} rad/s ({relative[i]:.0%})", color=color,
                weight="bold", fontsize=ERROR, ha=align, va="center", bbox=BOX)


def plot_squares(ax, squared, ratios):
    ax.set(xlim=(0, 10), ylim=(-1.04, 6.9))
    ax.set_aspect("equal")
    ax.set_axis_off()
    for i, (name, color, center) in enumerate(zip(("Slow", "Fast"), (BLUE, ORANGE), CENTERS)):
        n = round(np.sqrt(squared[i]/squared[0]))
        side = n*CELL
        left = center-side/2
        for row in range(n):
            for col in range(n):
                ax.add_patch(Rectangle((left+col*CELL, BOTTOM+row*CELL), CELL, CELL,
                                       fc=color, ec="none", antialiased=False))
        # Draw shared dividers once, leaving the outside dimensions unchanged.
        for offset in CELL*np.arange(1, n):
            line = dict(color="white", lw=GRID_WIDTH, solid_capstyle="butt")
            ax.plot([left, left+side], [BOTTOM+offset]*2, **line)
            ax.plot([left+offset]*2, [BOTTOM, BOTTOM+side], **line)
        ax.text(center, BOTTOM+side+.39, f"{squared[i]:.2f}", color=color,
                fontsize=VALUE, ha="center", va="center", weight="bold")
        ax.text(center, BOTTOM-.52, name, color=INK, fontsize=AXIS, ha="center", va="center")
    a, b = CENTERS
    ax.plot([a, a, b, b], [BRACKET-DROP, BRACKET, BRACKET, BRACKET-DROP], color=TEXT, lw=1.15)
    ax.text((a+b)/2, BRACKET, f"{ratios[1]:.0f}×", weight="bold", color=INK,
            fontsize=RATIO, ha="center", va="center", bbox=dict(BOX, pad=4))


def draw():
    x, curves, error, relative, squared, ratios = calculate()
    fig = plt.figure(figsize=SIZE)
    left, right = fig.add_axes(LEFT), fig.add_axes(RIGHT)
    plot_curves(left, x, curves, error, relative)
    plot_squares(right, squared, ratios)
    fig.add_artist(Line2D([SPLIT]*2, [.045, .966], transform=fig.transFigure, lw=.95, color=GRID))
    for pos, title in [(.027, "(a) Equal relative error at both speeds"),
                       (SPLIT+.026, "(b) Squared error at peak velocity")]:
        fig.text(pos, TITLE_Y, title, va="center", fontsize=TITLE, color=INK, weight="bold")
    mid = (1+SPLIT)/2
    fig.text(mid, SUB_Y, f"Each cell = {squared[0]:.2f} rad²/s²", fontsize=AXIS,
             ha="center", va="center", color=TEXT)
    fig.text(mid, FOOT_Y, f"{ratios[0]:.0f}× absolute error • {ratios[1]:.0f}× squared error",
             ha="center", va="center", weight="bold", color=INK, fontsize=FOOT)
    fig.canvas.draw()
    boxes = [p.get_window_extent() for p in right.patches]
    assert len(boxes) == 1+round(ratios[1])
    np.testing.assert_allclose([(b.width, b.height) for b in boxes], boxes[0].width)
    np.testing.assert_allclose(boxes[0].y0, min(b.y0 for b in boxes[1:]))
    np.testing.assert_allclose(boxes[-1].x1-boxes[1].x0, ratios[0]*boxes[0].width)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"figures/Figure6")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({**STYLE, "font.family": "sans-serif",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "axes.labelsize": AXIS, "axes.labelcolor": INK,
                         "xtick.labelsize": TICK, "ytick.labelsize": TICK, "text.color": TEXT,
                         "svg.fonttype": "none", "svg.hashsalt": STEM, "pdf.fonttype": 42,
                         "savefig.facecolor": "white"}):
        fig = draw()
        for ext in ("png", "svg", "pdf"):
            fig.savefig(out/f"{STEM}.{ext}", dpi=600)
        fig.savefig(out/f"{STEM}_preview.png", dpi=1800/SIZE[0])
        plt.close(fig)


if __name__ == "__main__":
    main()
