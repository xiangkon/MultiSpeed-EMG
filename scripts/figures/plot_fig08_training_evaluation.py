"""Figure 8. Paired evaluation schematic for one participant, architecture and seed."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

try:
    from plot_style import STYLE
except ModuleNotFoundError:
    STYLE = {}

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent if HERE.parts[-2:] == ("scripts", "figures") else HERE
STEM = "Fig08_training_evaluation"

# Layout in isotropic units, origin at top left. Font sizes in points.
W, H, INCHES = 1400, 742, 14
FONTS = ["Arial", "Liberation Sans", "DejaVu Sans"]
TITLE, CENTER_TITLE, HEADER, SPEED, MODEL = 18, 16, 12.5, 13.5, 13
RMSE, BOTTOM_TITLE, FORMULA, CHANGE = 14, 16, 21, 14
NAMES = ("Slow", "Normal", "Fast")
COLORS = ("#206AAA", "#248573", "#CC6019")
SHARED, INK, TEXT, PANEL, RULE = "#7555A4", "#182F47", "#496076", "#F2F6FA", "#CBD8E5"
ROWS = (195, 325, 455)
TITLE_Y, HEAD_Y, HEAD_RULE, DIVIDER = 43, 93, 120, 555
DATA, LABEL, NET, TEST, MIX, BATCH, RIGHT = 65, 157, 327, 675, 1015, 1170, 1325
CELL, GAP = 18, 3
BATCH_GRID = np.array([[0, 2, 1], [1, 0, 2], [2, 1, 0], [0, 1, 2]])
TINTS = np.array([[.78, 1., .62, .88], [.98, .66, .91, .75]])
LAYERS, RADIUS, DX, DY, NET_LABEL = (2, 3, 2, 1), 8, 30, 24, 53
PANEL_WIDTH, PANEL_TOP, PANEL_END = 252, 10, 532
BOX_W, BOX_H, WAVE_AMPS = 210, 83, (11, 19, 29)
ARROW_LW, HEAD_SIZE, LINK_LW = 1.55, 14, .98
TRAIN_ARROW, SINGLE_ARROW, MIX_ARROW = (207, 260), (390, 561), (940, 789)
BATCH_ARROW, FEED_X, FEED_DY, RMSE_DY = (1126, 1082), (1270, 1211), 30, 24
BOTTOM_X, BOTTOM_Y, FORM_Y = 725, 593, 666
ZERO_X, ZERO_Y, HALF_LENGTH, CAPTION_DX = 1061, 669, 261, 203
MIX_TERM = r"\mathrm{RMSE}_{g}^{\mathrm{mix}}"
SINGLE_TERM = r"\mathrm{RMSE}_{g}^{\mathrm{single}}"
DELTA = (r"$\Delta\mathrm{RMSE}_{g}\ (\%)="
         rf"\frac{{{MIX_TERM}-{SINGLE_TERM}}}{{{SINGLE_TERM}}}"
         r"\times 100\%$")


def tint(color, strength):
    return 1 - strength*(1-np.asarray(to_rgb(color)))


def label(ax, x, y, text, size, color=INK, bold=True):
    return ax.text(x, y, text, fontsize=size, color=color, ha="center", va="center",
                   weight="bold" if bold else "normal")


def arrow(ax, x1, x2, y, end_y=None, color=TEXT):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y if end_y is None else end_y),
                                 arrowstyle="-|>", color=color, lw=ARROW_LW,
                                 mutation_scale=HEAD_SIZE, shrinkA=0, shrinkB=0))


def samples(ax, x, y, speed=None):
    """Illustrative sample counts only, not the training batch size."""
    grid = BATCH_GRID if speed is None else np.full(TINTS.shape, speed)
    nr, nc = grid.shape
    for (r, c), idx in np.ndenumerate(grid):
        shade = 1 if speed is None else TINTS[r, c]
        xy = (x+(c-(nc-1)/2)*(CELL+GAP)-CELL/2, y+(r-(nr-1)/2)*(CELL+GAP)-CELL/2)
        ax.add_patch(Rectangle(xy, CELL, CELL, fc=tint(COLORS[idx], shade), ec="none"))


def network(ax, x, y, color, name, mirror=False):
    """Generic model icon, mirrored for right-to-left training."""
    previous = []
    for k, count in enumerate(LAYERS):
        cx = x+(k-(len(LAYERS)-1)/2)*DX*(-1 if mirror else 1)
        current = [(cx, y+DY*(j-(count-1)/2)) for j in range(count)]
        for px, py in previous:
            for tx, ty in current:
                ax.plot([px, tx], [py, ty], color=tint(color, .53), lw=LINK_LW)
        for point in current:
            ax.add_patch(Circle(point, RADIUS, fc=color, ec="white", lw=.8, zorder=3))
        previous = current
    label(ax, x, y+NET_LABEL, name, MODEL, color)


def test_set(ax, y, i):
    color = COLORS[i]
    ax.add_patch(FancyBboxPatch((TEST-BOX_W/2, y-BOX_H/2), BOX_W, BOX_H,
                 boxstyle="round,pad=0,rounding_size=7", fc=tint(color, .085),
                 ec=tint(color, .68), lw=1.1))
    label(ax, TEST-56, y, NAMES[i], SPEED, color)
    t = np.linspace(0, 1, 241)
    x = TEST-7 + (BOX_W/2-8)*t
    ax.plot([x[0], x[-1]], [y, y], color=tint(color, .3), lw=.85)
    wave = np.sin(2*np.pi*t)*np.sin(np.pi*t)
    ax.plot(x, y-WAVE_AMPS[i]*wave/np.max(wave), color=color, lw=1.85)


def experiment(ax):
    ax.add_patch(FancyBboxPatch((TEST-PANEL_WIDTH/2, PANEL_TOP), PANEL_WIDTH,
                 PANEL_END-PANEL_TOP, boxstyle="round,pad=0,rounding_size=10",
                 fc=PANEL, ec="none", zorder=0))
    label(ax, (TEST-PANEL_WIDTH/2)/2+10, TITLE_Y, "(a) Single-speed training", TITLE)
    label(ax, TEST, TITLE_Y, "Same test sets", CENTER_TITLE)
    label(ax, (TEST+PANEL_WIDTH/2+W)/2, TITLE_Y, "(b) Multi-speed training", TITLE)
    for x, name in [(110, "Training data"), (NET, "Independent models"),
                    (TEST, "Held-out cycles"), (MIX, "Shared model"),
                    (BATCH, "Mixed batch"), (RIGHT, "Training data")]:
        label(ax, x, HEAD_Y, name, HEADER, TEXT)
    for y in (HEAD_RULE, DIVIDER):
        ax.plot([22, W-22], [y, y], color=RULE, lw=1)

    middle = ROWS[1]
    branch = MIX_ARROW[0]
    ax.plot([branch, branch], [ROWS[0], ROWS[-1]], color=TEXT, lw=ARROW_LW)
    ax.plot([branch, MIX-DX*(len(LAYERS)-1)/2], [middle]*2, color=TEXT, lw=ARROW_LW)
    for i, (name, color, y) in enumerate(zip(NAMES, COLORS, ROWS)):
        samples(ax, DATA, y, i)
        label(ax, LABEL, y, name, SPEED, color)
        arrow(ax, *TRAIN_ARROW, y)
        network(ax, NET, y, color, "Model "+name[0])
        test_set(ax, y, i)
        for path, mode in [(SINGLE_ARROW, "single"), (MIX_ARROW, "mix")]:
            arrow(ax, *path, y)
            term = rf"$\mathrm{{RMSE}}_{{\mathrm{{{name[0]}}}}}^{{\mathrm{{{mode}}}}}$"
            label(ax, np.mean(path), y-RMSE_DY, term, RMSE, bold=False)
        samples(ax, RIGHT, y, i)
        label(ax, RIGHT, y+43, name, SPEED, color)
        arrow(ax, *FEED_X, y, middle+(i-1)*FEED_DY)
    samples(ax, BATCH, middle)
    arrow(ax, *BATCH_ARROW, middle)
    network(ax, MIX, middle, SHARED, "One model", mirror=True)


def evaluation(ax):
    # The denominator here is the paired test RMSE, not a training-fold reference.
    ax.plot([BOTTOM_X]*2, [DIVIDER+20, H-23], color=RULE, lw=1)
    label(ax, BOTTOM_X/2, BOTTOM_Y, "Paired comparison within each speed", BOTTOM_TITLE)
    label(ax, BOTTOM_X/2, FORM_Y, DELTA, FORMULA, bold=False)
    label(ax, ZERO_X, BOTTOM_Y, "Change in test RMSE", BOTTOM_TITLE)
    for direction, color, sign, description in [
            (-1, COLORS[1], "< 0", "Improved"), (0, TEXT, "0", "Unchanged"),
            (1, COLORS[2], "> 0", "Degraded")]:
        if direction:
            arrow(ax, ZERO_X, ZERO_X+direction*HALF_LENGTH, ZERO_Y, color=color)
        x = ZERO_X+direction*CAPTION_DX
        label(ax, x, ZERO_Y-28, sign, CHANGE, color)
        label(ax, x, ZERO_Y+32, description, CHANGE, color)
    ax.add_patch(Circle((ZERO_X, ZERO_Y), 6, fc=TEXT, ec="none", zorder=4))


def draw():
    np.testing.assert_array_equal(np.bincount(BATCH_GRID.ravel()), [4, 4, 4])
    fig = plt.figure(figsize=(INCHES, INCHES*H/W))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0), aspect="equal")
    ax.set_axis_off()
    experiment(ax)
    evaluation(ax)
    fig.canvas.draw()
    boxes = [t.get_window_extent() for t in ax.texts]
    for i, box in enumerate(boxes):
        if not fig.bbox.contains(*box.min) or not fig.bbox.contains(*box.max):
            raise ValueError(f"Clipped label: {ax.texts[i].get_text()}")
        if any(box.overlaps(b) for b in boxes[:i]):
            raise ValueError(f"Overlapping label: {ax.texts[i].get_text()}")
    for p in ax.patches:
        if isinstance(p, (Circle, Rectangle)):
            extent = p.get_window_extent()
            np.testing.assert_allclose(extent.width, extent.height)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"figures/Figure8")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({**STYLE, "font.family": "sans-serif", "font.sans-serif": FONTS,
                         "mathtext.fontset": "stix", "svg.fonttype": "none",
                         "svg.hashsalt": STEM, "pdf.fonttype": 42, "savefig.facecolor": "white"}):
        fig = draw()
        for ext in ("png", "svg", "pdf"):
            fig.savefig(out/f"{STEM}.{ext}", dpi=600)
        fig.savefig(out/f"{STEM}_preview.png", dpi=2000/INCHES)
        plt.close(fig)


if __name__ == "__main__":
    main()
