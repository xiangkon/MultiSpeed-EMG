"""Draw the CSEB loss example with NumPy and Matplotlib. No experimental inputs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import FormatStrFormatter

try:
    from plot_style import STYLE
except ModuleNotFoundError:
    STYLE = {"font.family": "sans-serif",
             "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]}

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent if HERE.parts[-2:] == ("scripts", "figures") else HERE
STEM = "Fig07_CSEB_loss"

# Illustrative, fixed within-training reference and current mixed-training RMSE.
B = np.array([.20, .50, 1.00])
R = np.array([.30, .55, 1.00])
SPEED = ("Slow", "Normal", "Fast")
COLORS = ("#206AAA", "#248573", "#CC6019")
LIGHT, MEAN, REF = .31, "#7555A4", 1.
INK, TEXT, GRID, RULE, PANEL = "#182F47", "#496076", "#E4EAF0", "#D8E1EA", "#EEF3F8"
SIZE = (13.3, 8.15)
A = (.084, .454, .350, .362)
BARS = (.621, .454, .277, .362)
FLOW = (.022, .023, .956, .268)
TITLE_X, TITLE_Y, SUB_Y, DIVIDER, FLOW_TITLE = (.027, .563), .952, .884, .378, .332
GROUP_STEP, WIDTH, DIST, RATIO_WIDTH = 1., .285, .308, .49
VALUE_GAP, INNER_GAP, MAX_GAP = .032, .15, .055
NORM_X, NORM_Y, ARROW_HALF, NORM_DY = .492, .64, .043, .053
LINE_X, DASH = 1.026, (0, (4.5, 3))
TITLE, AXIS, TICK, LEGEND, VALUE, RATIO = 16.5, 13, 12, 11.5, 12.2, 13.5
NAME, FORMULA, SUBSTITUTION, RESULT, FINAL = 14.5, 17, 15.5, 16, 21
FRACTION_SIZE, OUTPUT_FORMULA = 21, 16
# Coordinates within the lower axes, shared by both branches.
ROWS = (.75, .25)
LABEL, SYMBOL, EQ1, TERMS, EQ2, ANSWER = .005, .165, .239, .36, .483, .535
ARROW, WEIGHT_X, JOIN, PLUS = (.57, .629), .672, (.716, .749, .789), .802
OUTPUT_X, OUTPUT_W, OUTPUT_H = .854, .146, .95
WEIGHT = 1 / 2


def calculate():
    if np.any(B <= 0) or R.shape != B.shape or len(B) != len(SPEED):
        raise ValueError("Check speed groups and positive reference RMSE")
    r = R / B
    mean, maximum = np.mean(r), np.max(r)
    loss = WEIGHT * mean + WEIGHT * maximum
    if np.array_equal(B, [.20, .50, 1.]) and np.array_equal(R, [.30, .55, 1.]):
        np.testing.assert_allclose(r, [1.50, 1.10, 1.00])
        np.testing.assert_allclose([mean, maximum, loss], [1.20, 1.50, 1.35])
    return r, mean, maximum, loss


def arrow(parent, transform, start, end, color, width=1.6):
    parent.add_artist(FancyArrowPatch(start, end, transform=transform, arrowstyle="-|>",
                      mutation_scale=14, lw=width, color=color, shrinkA=0, shrinkB=0))


def bars(fig, r, mean, winner):
    a, b = fig.add_axes(A), fig.add_axes(BARS)
    x = np.arange(len(SPEED))*GROUP_STEP
    for ax, ymax, step, label, fmt in [(a, 1.2, .2, "RMSE (rad/s)", "%.2f"),
                                       (b, 1.8, .4, "RMSE ratio", "%.1f")]:
        ax.set_xticks(x, SPEED)
        ax.set_yticks(np.arange(0, ymax+1e-8, step))
        ax.yaxis.set_major_formatter(FormatStrFormatter(fmt))
        ax.set_ylim(0, ymax)
        ax.set_xlim(x[0]-.5*GROUP_STEP, x[-1]+.5*GROUP_STEP)
        ax.set_ylabel(label, labelpad=9)
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.tick_params(length=0, pad=7)
    light = [LIGHT*np.array(to_rgb(c)) + (1-LIGHT) for c in COLORS]
    handles = []
    for dx, values, colors, weight in [(-DIST/2, B, light, "normal"),
                                       (DIST/2, R, COLORS, "bold")]:
        a.bar(x+dx, values, WIDTH, color=colors)
        handles.append(tuple(Rectangle((0, 0), 1, 1, fc=c) for c in colors))
        for pos, val in zip(x+dx, values):
            a.text(pos, val+VALUE_GAP, f"{val:.2f}", ha="center", va="bottom",
                   color=INK, fontsize=VALUE, weight=weight)
    a.legend(handles, [r"Single-speed reference  $B_g$", r"Mixed training  $R_g$"],
             handler_map={tuple: HandlerTuple(ndivide=None, pad=.10)}, ncol=2,
             loc="center", bbox_transform=fig.transFigure,
             bbox_to_anchor=(A[0]+A[2]/2, SUB_Y), frameon=False, fontsize=LEGEND,
             handlelength=2.6, columnspacing=1.4, handletextpad=.5)
    fig.text(NORM_X, NORM_Y+NORM_DY, "Normalize", weight="bold", fontsize=AXIS,
             ha="center", va="center", color=INK)
    arrow(fig, fig.transFigure, (NORM_X-ARROW_HALF, NORM_Y), (NORM_X+ARROW_HALF, NORM_Y), INK)
    fig.text(NORM_X, NORM_Y-NORM_DY, r"$r_g = R_g\,/\,B_g$", fontsize=FORMULA,
             ha="center", va="center", color=INK)
    fig.text(BARS[0]+BARS[2]/2, SUB_Y, f"{REF:.2f} = single-speed reference level",
             ha="center", va="center", fontsize=AXIS, color=TEXT)
    b.bar(x, r, RATIO_WIDTH, color=COLORS)
    for level, color, name in [(REF, TEXT, "Ref."), (mean, MEAN, "Mean")]:
        b.axhline(level, color=color, ls=DASH, lw=1.45, zorder=3)
        b.text(LINE_X, level, f"{name} {level:.2f}", transform=b.get_yaxis_transform(),
               va="center", color=color, weight="bold", fontsize=TICK)
    for pos, val in zip(x, r):
        y = val-INNER_GAP
        for level in sorted([REF, mean], reverse=True):
            if abs(y-level) < .105:
                y = level-.135
        b.text(pos, y, f"{val:.2f}", ha="center", va="center", weight="bold",
               color="white", fontsize=RATIO, zorder=4)
    b.text(x[winner], r[winner]+MAX_GAP, "Max", ha="center", va="bottom",
           color=COLORS[winner], fontsize=RATIO, weight="bold",
           bbox=dict(fc="white", ec="none", pad=1.5))


def branches(fig, r, mean, maximum, loss, winner):
    ax = fig.add_axes(FLOW, xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()
    mid = np.mean(ROWS)

    def put(x, y, label, size, color=INK, weight="normal", ha="center"):
        ax.text(x, y, label, fontsize=size, color=color, weight=weight, ha=ha, va="center")

    nums = [f"{v:.2f}" for v in r]
    avg = r"$\frac{" + "+".join(nums) + "}{" + str(len(r)) + "}$"
    high = r"$\max(" + r",\,".join(nums) + ")$"
    specs = [("Mean", MEAN, r"$\frac{1}{G}\sum_{g=1}^{G} r_g$", avg, mean),
             ("Maximum", COLORS[winner], r"$\max_{1\leq g\leq G} r_g$", high, maximum)]
    for y, (name, color, symbol, terms, value) in zip(ROWS, specs):
        put(LABEL, y, name, NAME, color, "bold", "left")
        put(SYMBOL, y, symbol, FORMULA)
        for x in (EQ1, EQ2):
            put(x, y, "=", FORMULA, TEXT)
        put(TERMS, y, terms, FRACTION_SIZE if name == "Mean" else SUBSTITUTION)
        put(ANSWER, y, f"{value:.2f}", RESULT, color, "bold")
        arrow(ax, ax.transData, (ARROW[0], y), (ARROW[1], y), color)
        put(WEIGHT_X, y, f"× {WEIGHT:.1f}", NAME, TEXT, "bold")
        ax.plot(JOIN, [y, y, mid+(y-mid)*.15], color=color, lw=1.6)
    put(PLUS, mid, "+", FINAL, INK, "bold")
    arrow(ax, ax.transData, (PLUS+.014, mid), (OUTPUT_X-.006, mid), INK)
    ax.add_patch(Rectangle((OUTPUT_X, mid-OUTPUT_H/2), OUTPUT_W, OUTPUT_H, fc=PANEL, ec="none"))
    cx = OUTPUT_X+OUTPUT_W/2
    put(cx, mid+.307*OUTPUT_H, "CSEB Loss", NAME, INK, "bold")
    put(cx, mid, rf"$\frac{{1}}{{2}}({mean:.2f}+{maximum:.2f})$", OUTPUT_FORMULA, TEXT)
    put(cx, mid-.303*OUTPUT_H, f"{loss:.2f}", FINAL, INK, "bold")


def draw():
    r, mean, maximum, loss = calculate()
    winner = int(np.argmax(r))
    fig = plt.figure(figsize=SIZE)
    for x, y, title in [
        (TITLE_X[0], TITLE_Y, "(a) RMSE by movement speed"),
        (TITLE_X[1], TITLE_Y, "(b) Error relative to the reference"),
        (TITLE_X[0], FLOW_TITLE, "(c) Equal weighting of the mean and maximum ratios"),
    ]:
        fig.text(x, y, title, ha="left", va="center", fontsize=TITLE, weight="bold", color=INK)
    fig.add_artist(Line2D([.025, .975], [DIVIDER]*2, transform=fig.transFigure, color=RULE, lw=1))
    bars(fig, r, mean, winner)
    branches(fig, r, mean, maximum, loss, winner)
    fig.canvas.draw()
    labels = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text()]
    boxes = [t.get_window_extent() for t in labels]
    for i, box in enumerate(boxes):
        if not fig.bbox.contains(*box.min) or not fig.bbox.contains(*box.max):
            raise ValueError(f"Clipped: {labels[i].get_text()}")
        for j, other in enumerate(boxes[:i]):
            if box.overlaps(other):
                raise ValueError(f"Overlap: {labels[i].get_text()}, {labels[j].get_text()}")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"figures/Figure7")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({**STYLE, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "axes.labelsize": AXIS, "axes.labelcolor": INK,
                         "xtick.labelsize": TICK, "ytick.labelsize": TICK, "text.color": TEXT,
                         "mathtext.fontset": "stix", "svg.fonttype": "none", "svg.hashsalt": STEM,
                         "pdf.fonttype": 42, "savefig.facecolor": "white"}):
        fig = draw()
        for ext in ("png", "svg", "pdf"):
            fig.savefig(out/f"{STEM}.{ext}", dpi=600)
        fig.savefig(out/f"{STEM}_preview.png", dpi=2000/SIZE[0])
        plt.close(fig)


if __name__ == "__main__":
    main()
