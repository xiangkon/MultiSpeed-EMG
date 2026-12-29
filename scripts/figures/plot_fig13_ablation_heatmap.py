"""GTCA-Net structural ablations. Run with the pt interpreter from any directory."""
import argparse
import csv
import sys
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from plot_style import STYLE

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.gtca_baseline_statistics import ABLATION, SPEEDS, checked_csv, read_json
from src.bham_speed_decoding.analysis import signed_rank, holm

STEM = "Fig13_ablation_heatmap"
DATASETS = {"ultra": "ULTra", "bham": "BHaM"}
LABELS = {"A1": "w/o Local Temporal Conv.", "A2": "w/o Gated Branch",
          "A3": "w/o Temporal Encoding", "A4": "w/o Temporal Attention"}
GROUPS = ("Full", *LABELS, "A5")
ANCHORS = {-5: "#95D8C9", 0: "#FFFFFF", 10: "#FFD1A4",
           20: "#F69154", 30: "#D94E29", 40: "#A32D1D"}
INK, RULE = "#182F47", "#CFDAE4"
SIZE = (10.98, 6.5)
LEFT, CELL, GAP, BOTTOM, HEIGHT = 55, 176, 34, 35, 472
TITLE, SPEED, ROW, NUMBER = 16.5, 14, 13.4, 16.5
STAR = NUMBER*.79


def stars(p):
    return "*" * sum(p < cutoff for cutoff in (.05, .01, .001))


def statistics():
    manifest = read_json(ABLATION/"manifest.json")
    cfg = manifest["configs"]
    hashes = read_json(ABLATION/"evaluation.json")["outputs"]
    config = read_json(ROOT/"datasets/ULTra-MoCap/dataset_config.json")
    motion = config["effective_motion"]
    ids = sorted(set(motion["subjects"])-set(config["excluded_subjects"]))
    if (motion["review_status"] != "confirmed" or ids != [f"P{i:02}" for i in range(2,14)]
            or sorted(cfg["ultra"]["subjects"]) != ids or len(set(cfg["bham"]["subjects"])) != 22
            or tuple(manifest["groups"]) != GROUPS):
        raise ValueError("Unexpected ablation cohort or groups")
    raw = {}
    for row in checked_csv(ABLATION/"metrics.csv", hashes["metrics.csv"]):
        key = (row["dataset"], row["speed"], row["group"], row["subject"], int(row["seed"]))
        value = float(row["rmse"])
        if key in raw or not np.isfinite(value) or value <= 0 or not 0 < int(row["step"]) <= 5000:
            raise ValueError(key)
        raw[key] = value
    archive = {(r["dataset"], r["speed"], r["group"]): r
               for r in checked_csv(ABLATION/"paired.csv", hashes["paired.csv"])
               if r["metric"] == "rmse" and r["speed"] != "overall"}
    family = {}
    for dataset in DATASETS:
        c = cfg[dataset]
        people, seeds = c["subjects"], c["seeds"]
        if c["updates"] != 5000 or seeds != list(range(5)) or len(people) != len(set(people)):
            raise ValueError("Expected the five-seed 5k protocol")
        for speed in SPEEDS[dataset]:
            subjects = {group: np.array([[raw.pop((dataset, speed, group, person, seed))
                                           for seed in seeds] for person in people]).mean(axis=1)
                        for group in GROUPS}
            full = subjects["Full"]
            for variant in GROUPS[1:]:
                other = subjects[variant]
                delta = other-full
                key = dataset, speed, variant
                family[key] = dict(dataset=DATASETS[dataset], speed=speed, variant=variant,
                                   subjects=len(people), seeds=len(seeds), full_rmse_rad_s=full.mean(),
                                   ablation_rmse_rad_s=other.mean(),
                                   change_pct=100*(other.mean()-full.mean())/full.mean(),
                                   p_raw=signed_rank(delta))
    if raw or len(family) != 25 or family.keys() != archive.keys():
        raise ValueError("Incomplete or unexpected ablation records")
    adjusted = holm([r["p_raw"] for r in family.values()])
    for (key, row), p in zip(family.items(), adjusted, strict=True):
        saved = archive[key]
        np.testing.assert_allclose([row["ablation_rmse_rad_s"]-row["full_rmse_rad_s"],
                                    row["p_raw"], p], [float(saved[k]) for k in ("diff","p","holm")],
                                   rtol=1e-10, atol=1e-12, err_msg=str(key))
        row.update(p_holm=float(saved["holm"]), holm_family_size=len(family), stars=stars(p))
    print("Verified all 25 paired RMSE tests, including A5.")
    return {key: r for key, r in family.items() if key[2] in LABELS}


def scale():
    norm = Normalize(min(ANCHORS), max(ANCHORS))
    # Include each anchor exactly in the lookup table, especially zero.
    cmap = LinearSegmentedColormap.from_list("rmse", [(norm(x), c) for x, c in ANCHORS.items()],
                                             N=4501)
    for x, color in ANCHORS.items():
        np.testing.assert_allclose(cmap(norm(x))[:3], to_rgb(color), atol=1e-12)
    return norm, cmap


def contrast(rgba):
    rgb = np.asarray(rgba[:3])
    lum = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4) @ [.2126, .7152, .0722]
    return "white" if lum < .27 else INK


def draw(data):
    norm, cmap = scale()
    fig = plt.figure(figsize=SIZE, dpi=140)
    width, height = np.array(SIZE)*100

    def line(x1, x2, y):
        fig.add_artist(Line2D([x1/width, x2/width], [y/height]*2,
                              transform=fig.transFigure, color=RULE, lw=.85))

    def text(x, y, s, size, bold=False, ha="left", color=INK):
        return fig.text(x/width, y/height, s, ha=ha, va="center", fontsize=size,
                        color=color, weight="bold" if bold else "normal")

    top = BOTTOM+HEIGHT
    # Table 7 defines the ablation IDs used in the report.
    for i, variant in enumerate(LABELS):
        y = top-(i+.5)*HEIGHT/4
        text(LEFT/2, y, variant, ROW+1, True, ha="center")
    cells = []
    for letter, (dataset, name), left in zip("ab", DATASETS.items(), (LEFT, LEFT+3*CELL+GAP)):
        speeds = SPEEDS[dataset]
        panel_width = CELL*len(speeds)
        text(left, top+101, f"({letter})  {name}", TITLE, True)
        line(left, left+panel_width, top+69)
        ax = fig.add_axes([left/width, BOTTOM/height, panel_width/width, HEIGHT/height],
                          xlim=(0, len(speeds)), ylim=(4, 0))
        ax.set_axis_off()
        for j, speed in enumerate(speeds):
            text(left+(j+.5)*CELL, top+35, speed.title(), SPEED, ha="center")
            for i, variant in enumerate(LABELS):
                row = data[dataset, speed, variant]
                value, mark = row["change_pct"], row["stars"]
                if not norm.vmin <= value <= norm.vmax:
                    raise ValueError("Value out of color scale")
                fill = cmap(norm(value))
                rect = Rectangle((j, i), 1, 1, fc=fill, ec="white", lw=1.8)
                ax.add_patch(rect)
                cells.append(rect)
                s = f"{value:+.1f}%".replace("-", "−")
                print(name, speed, variant, s.replace("−","-"), mark)
                color = contrast(fill)
                number = ax.text(j+.5, i+.5, s, ha="center", va="center", color=color,
                                 fontsize=NUMBER, weight="bold")
                if mark:
                    # Measure the percentage, keeping numeric centers aligned in every row.
                    extent = number.get_window_extent(fig.canvas.get_renderer())
                    dx = extent.width*36/fig.dpi+2
                    ax.annotate(mark, (j+.5, i+.5), xytext=(dx, NUMBER*.035),
                                textcoords="offset points", ha="left", va="baseline",
                                fontsize=STAR, weight="bold", color=color)
    cax = fig.add_axes([(LEFT+5*CELL+GAP+32)/width, BOTTOM/height, 21/width, HEIGHT/height])
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                       ticks=list(ANCHORS), boundaries=np.linspace(-5, 40, 451))
    bar.solids.set_rasterized(False)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=12, length=3, pad=5, colors=INK)
    bar.set_label("Change in RMSE vs. Full (%)", fontsize=13, color=INK, labelpad=9)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = np.array([cell.get_window_extent().bounds for cell in cells])
    np.testing.assert_allclose(bounds[:, 2:], np.tile(bounds[0, 2:], (20, 1)))
    np.testing.assert_allclose(bounds[:, 1].reshape(5, 4), np.tile(bounds[:4, 1], (5, 1)))
    labels = [*fig.texts, *(t for ax in fig.axes[:2] for t in ax.texts),
              *cax.get_yticklabels(), cax.yaxis.label]
    boxes = [t.get_window_extent(renderer) for t in labels]
    for i, box in enumerate(boxes):
        if not fig.bbox.contains(*box.min) or not fig.bbox.contains(*box.max):
            raise ValueError(f"Clipped: {labels[i].get_text()}")
        if any(box.overlaps(other) for other in boxes[:i]):
            raise ValueError(f"Overlapping: {labels[i].get_text()}")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"figures/Figure13")
    out = parser.parse_args().out
    data = statistics()
    with plt.rc_context({**STYLE, "svg.hashsalt": STEM, "svg.fonttype": "none", "pdf.fonttype": 42}):
        fig = draw(data)
        out.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "svg", "pdf"):
            fig.savefig(out/f"{STEM}.{ext}", dpi=600)
        fig.savefig(out/f"{STEM}_preview.png", dpi=160)
        plt.close(fig)
    with (out/"Fig13_ablation_statistics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(next(iter(data.values()))))
        writer.writeheader()
        for variant, dataset in product(LABELS, DATASETS):
            writer.writerows(data[dataset, speed, variant] for speed in SPEEDS[dataset])


if __name__ == "__main__":
    main()
