"""Shared Matplotlib settings for full-width research figures."""

TEXT = "#203344"
AXIS = "#526879"
GRID = "#DCE3E7"
TEAL = "#007F73"
PARTICIPANT = dict(color="#9BAFBE", lw=0.8, alpha=0.72, marker="o",
                   ms=3.3, markeredgewidth=0, linestyle="-")
MEDIAN = dict(color=TEAL, lw=2.4, marker="o", ms=6.6, markeredgecolor="white",
              markeredgewidth=0.8, linestyle="-", zorder=4)
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT,
    "axes.labelsize": 9, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.edgecolor": AXIS, "axes.linewidth": 0.75, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": TEXT, "ytick.color": TEXT, "xtick.major.size": 0,
    "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 5,
    "legend.frameon": False, "legend.fontsize": 9,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "savefig.dpi": 600,
    "svg.fonttype": "none", "pdf.fonttype": 42,
}
