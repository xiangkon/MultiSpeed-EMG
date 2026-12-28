"""Export annotated BHaM elbow trials at their original 3000 Hz sample rate."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parent / "datasets" / "BHaM_2026"
TASK = "Biodex_RoM_Elbow"
MUSCLES = "FCR BRD TRIlong BIC FCU ECR FDP ECU FDS EDC".split()
LABELS = {"60": "60degps", "120": "120degps", "NA": "Metronome"}


def export_csv(path, columns, data):
    """Write a new file or check an existing one, without overwriting it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            for start in range(0, len(data), 10000):
                block = data[start:start + 10000]
                fields = [col.astype(np.int64).tolist() if name in ("Frame", "Sub Frame", "Trial")
                          else col.tolist() for name, col in zip(columns, block.T)]
                writer.writerows(zip(*fields))
    with path.open(encoding="utf-8") as stream:
        if stream.readline().strip().split(",") != columns:
            raise ValueError(f"Unexpected header in {path}")
        if not np.array_equal(np.loadtxt(stream, delimiter=","), data):
            raise ValueError(f"CSV differs from source data in {path}")


def convert(subject, rows):
    with h5py.File(ROOT / "data" / f"{subject}_{TASK}.h5", "r") as h5:
        group = h5[f"{subject}/{TASK}"]
        bounds = group.attrs["TrialBounds"]
        emg, joint = group["Emg/Raw"], group["JointAngles/Raw"]
        emg_cols = list(emg.attrs["Columns"])
        joint_cols = list(joint.attrs["Columns"])
        muscles = [m for m in MUSCLES if m in emg_cols]
        keys = ["time", "Frame", "SubFrame"]
        if (emg_cols[:3] != keys or sorted(emg_cols[3:]) != sorted(muscles)
                or joint_cols != keys + ["Velocity", "Position"]):
            raise ValueError(f"{subject}: unexpected channel names")
        if len(bounds) != len(rows) or len(rows) != group.attrs["TrialsTotal"]:
            raise ValueError(f"{subject}: inconsistent trial counts")
        time = emg[:, 0]
        if not np.all(np.diff(time) > 0):
            raise ValueError(f"{subject}: non-monotonic timestamps")

        # HDF5 has full-precision boundaries. The QC table rounds times to 7 decimals.
        trials = defaultdict(list)
        last_end = 0
        for row, bound in zip(rows, bounds):
            tag = row["nominal_deg_s"]
            trial = int(row["trial"])
            start, end = bound[[3, 6]]
            left, right = np.searchsorted(time, [start, end])
            if (trial != bound[0] or (tag == "NA") != (subject == "B030")
                    or abs(start - float(row["start_s"])) > 1e-7
                    or abs(end - float(row["end_s"])) > 1e-7
                    or left < last_end or right <= left or right - left != int(row["samples"])):
                raise ValueError(f"{subject}: inconsistent trial {trial}")
            last_end = right
            trials[tag].append((trial, left, right))

        counts = Counter()
        for tag, spans in trials.items():
            # Only samples inside [start, end) are annotated. Keep gaps in source time.
            ids = np.concatenate([np.full(b - a, n) for n, a, b in spans])
            signals = np.concatenate([emg[a:b] for _, a, b in spans])
            angles = np.concatenate([joint[a:b] for _, a, b in spans])
            if not np.array_equal(signals[:, :3], angles[:, :3]):
                raise ValueError(f"{subject}: EMG and joint timestamps or frames differ")
            folder = ROOT / subject / "Elbow Flexion"
            name = f"{subject}_ElbowFlexion_{LABELS[tag]}.csv"
            shared = np.column_stack((signals[:, :3], ids))
            header = ["time", "Frame", "Sub Frame", "Trial"]
            channels = signals[:, [emg_cols.index(m) for m in muscles]]
            export_csv(folder / "EMG" / name, header + muscles,
                       np.column_stack((shared, channels)))
            export_csv(folder / "JointAngles" / name, header + joint_cols[3:],
                       np.column_stack((shared, angles[:, 3:])))
            counts[tag] = len(ids)
        return counts


def main():
    subjects = defaultdict(list)
    with (ROOT / "trial_bounds.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            subjects[row["subject"]].append(row)
    sources = {p.name.split("_")[0] for p in (ROOT / "data").glob(f"*_{TASK}.h5")}
    if not sources or sources != subjects.keys():
        raise ValueError("HDF5 subjects and trial_bounds.csv do not match")
    totals = Counter()
    for subject, rows in subjects.items():
        counts = convert(subject, rows)
        totals.update(counts)
        print(subject, "verified samples per modality", dict(counts), flush=True)
    print("Total samples per modality", dict(totals))


if __name__ == "__main__":
    main()
