"""Plot paired test-label RMS by speed. Run with Python in the pt environment."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_style import GRID, MEDIAN, PARTICIPANT, STYLE, TEAL

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "outputs/gtca_l13_ablations/l13_5k_v1_20261226"
STEM = "fig01_angular_velocity_rms"
PANELS = {
    "ultra": ("ULTra-MoCap", {"slow": "Slow", "normal": "Normal", "fast": "Fast"}, 2),
    "bham": ("BHaM", {"slow": "60°/s", "fast": "120°/s"}, 0.5),
}


def read_data(run):
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    configs = manifest["configs"]
    ultra = [f"P{i:02d}" for i in range(2, 14)]
    if sorted(configs["ultra"]["subjects"]) != ultra or len(set(configs["bham"]["subjects"])) != 22:
        raise ValueError("Unexpected participant cohort")
    records = {}
    with (run / "metrics.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["dataset"], r["subject"], r["speed"])
            rep = (r["group"], int(r["seed"]))
            block = records.setdefault(key, {})
            if rep in block:
                raise ValueError(f"Duplicate record: {key}, {rep}")
            block[rep] = (int(r["windows"]), float(r["target_rms"]))

    subjects, summary, panels = [], [], {}
    for dataset, (name, speeds, _) in PANELS.items():
        cfg = configs[dataset]
        expected = set(product(manifest["groups"], cfg["seeds"]))
        ids = cfg["subjects"]
        if len(ids) != len(set(ids)) or len(expected) != 30:
            raise ValueError(f"Unexpected design for {dataset}")
        values = np.empty((len(ids), len(speeds)))
        for i, subject in enumerate(ids):
            for j, (speed, label) in enumerate(speeds.items()):
                key = dataset, subject, speed
                block = records.pop(key, {})
                if block.keys() != expected:
                    raise ValueError(f"Incomplete model/seed coverage: {key}")
                windows, rms = block["Full", 0]
                if windows <= 0 or rms <= 0 or not np.isfinite(rms) or any(
                    n != windows or not np.isclose(x, rms, rtol=1e-12, atol=0)
                    for n, x in block.values()
                ):
                    raise ValueError(f"Inconsistent test windows or RMS: {key}")
                values[i, j] = rms
                subjects.append(dict(dataset=name, subject=subject, speed=label,
                                     target_rms_rad_s=rms, windows=windows))
        medians = np.median(values, axis=0)
        for label, x, median in zip(speeds.values(), values.T, medians):
            summary.append(dict(dataset=name, speed=label, n=len(x), median=median,
                                mean=x.mean(), std=x.std(ddof=1), min=x.min(), max=x.max()))
        increasing = np.all(np.diff(values, axis=1) > 0, axis=1)
        print(name, values.shape, medians, "ratio", medians[-1] / medians[0],
              "increasing", increasing.sum(), "exceptions", np.array(ids)[~increasing])
        panels[dataset] = values, medians
    if records:
        raise ValueError(f"Unexpected records: {list(records)[:3]}")
    return subjects, summary, panels


def draw(panels):
    fig, axes = plt.subplots(1, 2, figsize=(180 / 25.4, 85 / 25.4))
    fig.subplots_adjust(left=0.084, right=0.978, top=0.79, bottom=0.194, wspace=0.24)
    for letter, ax, dataset in zip("ab", axes, PANELS):
        name, speeds, step = PANELS[dataset]
        values, medians = panels[dataset]
        x = np.arange(len(speeds))
        lines = ax.plot(x, values.T, **PARTICIPANT)
        median_line, = ax.plot(x, medians, **MEDIAN)
        ax.set_title(f"({letter}) {name} (n = {len(values)})", pad=9)
        ax.set_ylabel("RMS of elbow angular velocity (rad/s)", labelpad=7)
        ax.set_xticks(x, list(speeds.values()))
        margin = 0.17 * x[-1]
        ax.set_xlim(-margin, x[-1] + margin)
        top = values.max() * 1.13
        ax.set_yticks(np.arange(0, top, step))
        ax.set_ylim(0, top)
        ax.plot([0, 1], [-0.159] * 2, transform=ax.transAxes, clip_on=False,
                color=GRID, lw=0.7)
        style = dict(color=TEAL, weight="bold", va="center", fontsize=9.5)
        ax.text(-0.02, -0.234, "Median", ha="right", transform=ax.transAxes, **style)
        for pos, y in zip(x, medians):
            ax.text(pos, -0.234, f"{y:.2f}", ha="center",
                    transform=ax.get_xaxis_transform(), **style)
    fig.legend([lines[0], median_line], ["Participants", "Median"], ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, 0.995), columnspacing=3)
    fig.canvas.draw()
    left, right = (ax.get_window_extent() for ax in axes)
    np.testing.assert_allclose(left.bounds[1:], right.bounds[1:], atol=1e-6)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--out", type=Path, default=ROOT / "docs/figures")
    parser.add_argument("--audit", action="store_true",
                        help="Also run nature-figure alignment checks (skill scripts on PYTHONPATH)")
    args = parser.parse_args()
    subjects, summary, panels = read_data(args.run)
    (args.out / "data").mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig = draw(panels)
        if args.audit:
            from audit_panel_alignment import require_matplotlib_panel_alignment
            require_matplotlib_panel_alignment(fig)
        fig.savefig(args.out / f"{STEM}.svg")
        fig.savefig(args.out / f"{STEM}.pdf")
        fig.savefig(args.out / f"{STEM}.png", dpi=STYLE["savefig.dpi"])
        plt.close(fig)
    for suffix, rows in (("subjects", subjects), ("summary", summary)):
        path = args.out / "data" / f"{STEM}_{suffix}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
