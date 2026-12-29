"""Conceptual Figure 4. Run with the pt environment, no dataset required."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

try:
    from plot_style import STYLE
except ModuleNotFoundError:  # Also support copying just this script outside the repo.
    STYLE = {"font.family": "sans-serif",
             "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"]}

STEM = "Fig04_temporal_feature_fusion"
DEFAULT = Path(__file__).resolve().parents[2] / "figures/Figure4" if (
    Path(__file__).resolve().parent.name == "figures"
) else Path(__file__).resolve().parent / "Figure4"

# Coordinates are isotropic design units, measured from the top left.
WIDTH, HEIGHT, INCHES = 800, 500, 8
X, MID, OUT = 165, 456, 707
CENTERS = (122, 347)
CELL, GAP, ROW_OFFSET = 13.5, 1.05, 34
TITLE_DY, MARK_DY, TIME_DY, LABEL_DY = -102, -80, 72, 87
RULES, LEGEND_Y = (225, 450), 475
MARGIN, ARROW_GAP, ARROW_WIDTH, HEAD = 19, 12, 1.05, 10
JOIN, BEND = 544, 31
PAD, FRAME_WIDTH, DASH = 7, 1.45, (4, 2.7)
TITLE, BODY, SMALL, PHASE = 12.5, 10.6, 10, 10.8
BLUE, ORANGE, PURPLE = "#206AAA", "#CC6019", "#7555A4"
NAVY, GRAY, RULE = "#182F47", "#496076", "#CBD5DE"
SEED, NOISE = 20, .036
BASE = np.array([
    [.14, .54, .98, .71, .33, .16, .12, .27, .57, .85, .47, .15],
    [.09, .11, .15, .17, .36, .87, 1., .62, .27, .11, .10, .11],
])
PHASES = [(3, "I", BLUE, "First triceps burst"),
          (6, "II", ORANGE, "Biceps burst"),
          (10, "III", BLUE, "Second triceps burst")]


def features():
    rng = np.random.default_rng(SEED)
    gain = np.array([.90, 1.03, .81, .96])[None, :, None]
    tr, bi = np.clip(BASE[:, None, :] * gain + rng.normal(0, NOISE, (2, 4, 12)), .04, 1)
    pooled = [a.mean(axis=1, keepdims=True) for a in (tr, bi)]
    vector = np.vstack(pooled)
    sequence = np.vstack((tr, bi))
    final = sequence.mean(axis=1, keepdims=True)
    np.testing.assert_array_equal(vector, final)
    return (tr, bi), pooled, vector, sequence, final


def draw():
    fig = plt.figure(figsize=(INCHES, INCHES * HEIGHT / WIDTH), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0), aspect="equal")
    ax.set_axis_off()

    def text(x, y, label, color=GRAY, size=BODY, bold=False, align="center"):
        ax.text(x, y, label, color=color, fontsize=size, ha=align, va="center",
                fontweight="bold" if bold else "normal", linespacing=1.18)

    def arrow(left, right, y):
        ax.add_patch(FancyArrowPatch((left, y), (right, y), arrowstyle="-|>",
                     mutation_scale=HEAD, color=GRAY, lw=ARROW_WIDTH, shrinkA=0, shrinkB=0))

    def matrix(x, y, values, color=None):
        rows, cols = values.shape
        for (i, j), value in np.ndenumerate(values):
            rgb = np.array(to_rgb(color or (BLUE if i < 4 else ORANGE)))
            xy = x + (j - cols/2)*CELL + GAP/2, y + (i - rows/2)*CELL + GAP/2
            ax.add_patch(Rectangle(xy, CELL-GAP, CELL-GAP, ec="none",
                                   fc=1 - value*(1-rgb)))

    def frame(x, y, cols):
        w, h = cols*CELL + 2*PAD, 8*CELL + 2*PAD
        ax.add_patch(Rectangle((x-w/2, y-h/2), w, h, fill=False, ec=PURPLE,
                               lw=FRAME_WIDTH, ls=(0, DASH)))

    def markers(x, y):
        for col, numeral, color, _ in PHASES:
            pos = x + (col-6.5)*CELL
            text(pos, y+MARK_DY, numeral, color, PHASE, True)
            ax.plot([pos, pos], [y+MARK_DY+9, y-4*CELL-PAD-2], color=RULE, lw=1)

    inputs, pooled, vector, sequence, final = features()
    half = CELL * 6
    start = X + half + ARROW_GAP
    for row, y in enumerate(CENTERS):
        title = ("(a) Temporal pooling before fusion", "(b) Fusion before temporal pooling")[row]
        text(MARGIN, y+TITLE_DY, title, NAVY, TITLE, True, "left")
        markers(X, y)
        arrow(X-half, X+half, y+TIME_DY)
        text(X, y+LABEL_DY, "Time", size=SMALL)
        for i, (name, color) in enumerate((("Triceps", BLUE), ("Biceps", ORANGE))):
            cy = y + (2*i-1)*ROW_OFFSET
            text(X-half-10, cy, name, color, BODY, True, "right")
            matrix(X, cy, inputs[i], color)
            if row == 0:
                end = MID-CELL/2-ARROW_GAP
                arrow(start, end, cy)
                text((start+end)/2, cy-16, "Temporal pooling")
                matrix(MID, cy, pooled[i], color)
                ax.plot([MID+CELL/2+ARROW_GAP, JOIN-BEND, JOIN], [cy, cy, y],
                        lw=ARROW_WIDTH, color=GRAY, solid_capstyle="butt")
            else:
                arrow(start, MID-half-PAD-ARROW_GAP, cy)

    a, b = CENTERS
    end = OUT-CELL/2-PAD-ARROW_GAP
    arrow(JOIN, end, a)
    text((JOIN+end)/2, a-16, "Feature fusion", PURPLE, BODY, True)
    text(MID, a+LABEL_DY, "Single-muscle vectors")
    matrix(OUT, a, vector)
    frame(OUT, a, 1)
    text(OUT, a+LABEL_DY, "Fused vector", PURPLE, BODY, True)

    text((X+MID-PAD)/2, b, "Time-aligned\nfusion", PURPLE, SMALL, True)
    matrix(MID, b, sequence)
    markers(MID, b)
    frame(MID, b, 12)
    text(MID, b+LABEL_DY, "Fused sequence", PURPLE, BODY, True)
    start, end = MID+half+PAD+ARROW_GAP, OUT-CELL/2-ARROW_GAP
    arrow(start, end, b)
    text((start+end)/2, b-16, "Temporal pooling")
    matrix(OUT, b, final)
    text(OUT, b+LABEL_DY, "Pooled vector")

    for y in RULES:
        ax.plot([MARGIN, WIDTH-MARGIN], [y, y], color=RULE, lw=.8)
    for x, (_, numeral, color, label) in zip((92, 341, 548), PHASES):
        text(x, LEGEND_Y, numeral, color, PHASE, True, "right")
        text(x+10, LEGEND_Y, label, align="left")
    fig.canvas.draw()
    boxes = [t.get_window_extent() for t in ax.texts]
    for i, box in enumerate(boxes):
        if not fig.bbox.contains(*box.min) or not fig.bbox.contains(*box.max):
            raise ValueError("Text outside canvas")
        if any(box.overlaps(other) for other in boxes[:i]):
            raise ValueError("Overlapping labels")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({**STYLE, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "svg.hashsalt": STEM, "savefig.facecolor": "white"}):
        fig = draw()
        for ext in ("png", "svg", "pdf"):
            fig.savefig(out / f"{STEM}.{ext}", dpi=600)
        fig.savefig(out / f"{STEM}_preview.png", dpi=1600/INCHES)
        plt.close(fig)


if __name__ == "__main__":
    main()
