"""Figure 11. Frozen first-stage mixed baselines vs Full, 5,000-step report."""
import argparse
import csv
import sys
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from plot_style import STYLE

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.gtca_baseline_statistics import ABLATION, BHAM, ULTRA, SPEEDS, checked_csv, read_json
from src.bham_speed_decoding.analysis import signed_rank, holm
from src.ultra_speed_decoding.gtca_interval_baselines import _load as frozen_ultra

STEM = "Fig11_model_performance"
BH_RUN = BHAM / "bham_dual_v1_20261225_165943"
DATASETS = {"ultra": "ULTra", "bham": "BHaM"}
MODELS = ("MLP", "CNN", "CNN-LSTM", "GTCA-Net")
METRICS = {"rmse": "RMSE (rad/s) ↓", "nrmse": "NRMSE ↓", "r2": "R² ↑"}
COLORS = ("#C5B4D4", "#F4C28F", "#9EBED9", "#50B3A5")
INK, TEAL = "#20374A", "#007F73"
SIZE, WIDTH, STEP = (13, 14.6), .176, .198
OFFSETS = (np.arange(4)-1.5)*STEP
ERROR = dict(ecolor=INK, elinewidth=1.55, capsize=5.25, capthick=1.55, zorder=4)


def load_data():
    # Report sections on first-stage baselines and the Full ablation archive.
    cfg = read_json(ABLATION/"manifest.json")["configs"]
    motion = read_json(ROOT/"datasets/ULTra-MoCap/dataset_config.json")
    ids = {k: sorted(cfg[k]["subjects"]) for k in DATASETS}
    confirmed = motion["effective_motion"]
    if (confirmed["review_status"] != "confirmed" or
            sorted(set(confirmed["subjects"])-set(motion["excluded_subjects"])) != ids["ultra"]
            or ids["ultra"] != [f"P{i:02d}" for i in range(2, 14)]
            or len(set(ids["bham"])) != 22 or len(ids["bham"]) != 22):
        raise ValueError("Unexpected test cohort")
    rows, scope = {}, {}

    def add(dataset, model, subject, speed, seed, row):
        key = dataset, model, subject, speed, int(seed)
        n = int(row.get("windows", row.get("sample_count")))
        vals = np.array([float(row[m]) for m in METRICS])
        rmse, nrmse, r2 = vals
        if (key in rows or n < 1 or not np.isfinite(vals).all() or min(rmse, nrmse) <= 0
                or r2 >= 1 or int(row.get("step", 5000)) > 5000):
            raise ValueError(key)
        # Held-out count, target power and variance must agree across models/seeds.
        stats = (n, rmse/nrmse, rmse**2/(1-r2))
        expected = scope.setdefault((dataset, subject, speed), stats)
        np.testing.assert_allclose(stats, expected, rtol=1e-7, err_msg=str(key))
        rows[key] = vals

    digest = read_json(ABLATION/"evaluation.json")["outputs"]["metrics.csv"]
    for row in checked_csv(ABLATION/"metrics.csv", digest):
        if row["group"] == "Full":
            add(row["dataset"], MODELS[-1], row["subject"], row["speed"], row["seed"], row)
    for model, records in frozen_ultra(ULTRA.parent.parent).items():
        for (subject, condition, seed, speed), row in records.items():
            if condition == "mixed":
                add("ultra", model, subject, speed, seed, row)
    with (BH_RUN/"metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["condition"] == "mixed" and row["model"] != "gtca":
                model = row["model"].upper().replace("_", "-")
                add("bham", model, row["subject"], row["speed"], row["seed"], row)
    keys = {key for k in ids for key in product([k], MODELS, ids[k], SPEEDS[k], range(5))}
    if keys != rows.keys():
        raise ValueError(f"Unexpected data grid: {list(keys ^ rows.keys())[:3]}")
    # Pair by participant, taking the five seed means before any group statistics.
    return {(k, v): np.array([[[rows[k, model, s, v, seed] for seed in range(5)]
                               for s in ids[k]] for model in MODELS]).mean(axis=2)
            for k in ids for v in SPEEDS[k]}


def stars(p):
    return "*" * sum(p < threshold for threshold in (.05, .01, .001))


def statistics():
    data = load_data()
    records = []
    for j, metric in enumerate(METRICS):
        family = []
        for (k, speed), block in data.items():
            values = block[:, :, j]
            for i, x in enumerate(values):
                row = dict(dataset=DATASETS[k], speed=speed, metric=metric, model=MODELS[i],
                           n=len(x), seeds=5, mean=x.mean(), sd=x.std(ddof=1),
                           comparator="", p_raw="", p_holm="", stars="")
                if i < 3:
                    row.update(comparator=MODELS[-1], p_raw=signed_rank(x-values[-1]))
                    family.append(row)
                records.append(row)
        if len(family) != 15:
            raise ValueError("Expected 15 paired tests per metric")
        for row, p in zip(family, holm([r["p_raw"] for r in family]), strict=True):
            row.update(p_holm=float(p), stars=stars(p))
        print(metric, sum(bool(r["stars"]) for r in family), "/ 15 significant")
        for row in family:
            print(row["dataset"], row["speed"], row["model"], f'{row["mean"]:.5f}',
                  f'{row["p_holm"]:.5f}', row["stars"])
    return records


def groups(records, dataset, metric):
    for speed in SPEEDS[dataset]:
        rows = [r for r in records if r["metric"] == metric and
                r["dataset"] == DATASETS[dataset] and r["speed"] == speed]
        if tuple(r["model"] for r in rows) != MODELS:
            raise ValueError("Incomplete or reordered group")
        mean = np.array([r["mean"] for r in rows])
        sd = np.array([r["sd"] for r in rows])
        tests = [(i, rows[i]["stars"]) for i in (2, 1, 0) if rows[i]["stars"]]
        yield mean, sd, tests


# Vertical dimensions as fractions of each axes' height.
CLEARANCE, LAYER, TICK, HEADROOM = .054, .083, .022, .076


def limits(blocks):
    low = min(0., min((m-s).min() for m, s, _ in blocks))
    if low < 0:
        low = np.floor((low-.035)*10)/10
    # Reserve the exact stack height above each group's tallest SD cap.
    def top(m, s, tests):
        extra = HEADROOM + (CLEARANCE + (len(tests)-1)*LAYER if tests else 0)
        return low + (max(m+s)-low)/(1-extra)
    return low, max(top(*block) for block in blocks)


def panel(ax, blocks, dataset, metric, title, bounds):
    x = np.arange(len(blocks))
    ax.set_xlim(-.5, len(x)-.5)
    ax.set_ylim(*bounds)
    ax.set_xticks(x, [v.title() for v in SPEEDS[dataset]])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=8 if metric == "r2" else 6,
                                          steps=[1, 2, 2.5, 5, 10]))
    ax.set_title(title, loc="left", fontsize=16, pad=10, color=INK, weight="bold")
    ax.set_ylabel(METRICS[metric], fontsize=13, labelpad=9)
    ax.tick_params(axis="x", labelsize=13, pad=7)
    ax.tick_params(axis="y", labelsize=12, pad=6)
    ax.grid(axis="y", color="#DCE5EB", lw=.75)
    if bounds[0] < 0:
        ax.axhline(0, color="#728697", lw=.95, zorder=1.8)
    handles = []
    for i, model in enumerate(MODELS):
        handles.append(ax.bar(x+OFFSETS[i], [m[i] for m, _, _ in blocks], width=WIDTH,
                              yerr=[s[i] for _, s, _ in blocks], error_kw=ERROR,
                              color=COLORS[i], edgecolor=INK, lw=.7, zorder=2, label=model))
    height = bounds[1]-bounds[0]
    for j, (mean, sd, tests) in enumerate(blocks):
        for layer, (idx, mark) in enumerate(tests):
            a, b = j+OFFSETS[idx], j+OFFSETS[-1]
            y = max(mean+sd) + height*(CLEARANCE+layer*LAYER)
            ax.plot([a, a, b, b], [y-TICK*height, y, y, y-TICK*height],
                    lw=1.05, color=INK, solid_capstyle="butt", zorder=5)
            ax.annotate(mark, ((a+b)/2, y), xytext=(0, -2.5), textcoords="offset points",
                        ha="center", va="baseline", fontsize=15, weight="bold",
                        color=INK, zorder=6)
    return handles


def draw(records):
    fig, axes = plt.subplots(len(METRICS), 2, figsize=SIZE, dpi=130, width_ratios=[3, 2])
    fig.subplots_adjust(left=.085, right=.982, top=.916, bottom=.043, wspace=.20, hspace=.34)
    letters = iter("abcdef")
    for row, metric in enumerate(METRICS):
        panels = [list(groups(records, k, metric)) for k in DATASETS]
        shared = limits(panels[0]+panels[1]) if metric != "rmse" else None
        for ax, dataset, blocks in zip(axes[row], DATASETS, panels):
            title = f"({next(letters)})  {DATASETS[dataset]}"
            handles = panel(ax, blocks, dataset, metric, title, shared or limits(blocks))
    legend = fig.legend(handles, MODELS, ncol=4, loc="center", bbox_to_anchor=(.5, .977),
                        fontsize=14, frameon=False, handlelength=1.65, handletextpad=.6,
                        columnspacing=2.35)
    legend.get_texts()[-1].set(color=TEAL, weight="bold")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    widths = [p.get_window_extent().width for ax in axes.flat for p in ax.patches]
    np.testing.assert_allclose(widths, widths[0])
    for column in axes.T:
        positions = [[p.get_window_extent().x0 for p in ax.patches] for ax in column]
        for row in positions[1:]:
            np.testing.assert_allclose(positions[0], row)
    boxes = [legend.get_window_extent(renderer)]
    for ax in axes.flat:
        box = ax.get_tightbbox(renderer)
        if (not fig.bbox.contains(*box.min) or not fig.bbox.contains(*box.max)
                or any(box.overlaps(other) for other in boxes)):
            raise ValueError("Panel or legend collision")
        boxes.append(box)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"figures/Figure11")
    out = parser.parse_args().out
    records = statistics()
    with plt.rc_context({**STYLE, "text.color": INK, "axes.labelcolor": INK,
                         "svg.hashsalt": STEM, "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig = draw(records)
        out.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "svg", "pdf"):
            fig.savefig(out/f"{STEM}.{ext}", dpi=600)
        fig.savefig(out/f"{STEM}_preview.png", dpi=160)
        plt.close(fig)
    with (out/"Fig11_statistics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
