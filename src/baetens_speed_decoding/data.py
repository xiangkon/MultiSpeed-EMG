"""Baetens RF/BF windows with whole-Rep holdouts and segment-local filtering."""
import csv
from itertools import groupby
from pathlib import Path
import zlib

import numpy as np
from scipy.signal import butter, resample_poly, savgol_filter, sosfiltfilt

from src.motion_decoding.features import extract_amplitude_features
from src.visualization.baetens import (
    EMG_HEADER, EMG_HZ, GON_HEADER, GON_HZ, _matrix, _signal_files, _trials,
)


SPEEDS = ('slow', 'normal', 'fast')
SPLITS = ('train', 'val', 'test')
CHANNELS = ('RF', 'BF')
COHORT = tuple(f'Subject{i}' for i in (1, 3, 5, 6, 7, 8, 10, 11, 13, 14, 16, 18, 19, 20))
EMG_COLUMNS = [EMG_HEADER.index(name) for name in ('rectus femoris', 'biceps femoris')]
KNEE = GON_HEADER.index('RKneeAngleX')
DX = GON_HEADER.index('RKneeAngleDX')
BANDPASS = butter(4, (20, 450), fs=EMG_HZ, btype='bandpass', output='sos')


def _plan(csv_path):
    """Validate the locked cohort and whole-Rep partition before loading any signals."""
    plan = {subject: {speed: {} for speed in SPEEDS} for subject in COHORT}
    numeric = ('rep', 'segment', 'start_frame', 'right_off_frame', 'left_strike_frame',
               'stop_frame_exclusive', 'windows')
    with Path(csv_path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'subject', 'speed', 'status', 'split', *numeric}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError('Incomplete Baetens cycle header')
        for row in reader:
            sub, speed = row['subject'], row['speed']
            if sub not in plan or speed not in SPEEDS or None in row.values():
                raise ValueError(f'Unexpected Baetens cycle at line {reader.line_num}')
            for field in numeric:
                row[field] = int(row[field])
            plan[sub][speed].setdefault(row['rep'], []).append(row)

    counts = {s: 0 for s in SPLITS}
    for sub, speeds in plan.items():
        for speed, reps in speeds.items():
            numbers = sorted(reps)
            if len(numbers) < 3 or sum(map(len, reps.values())) < 10:
                raise ValueError(f'Insufficient Reps or cycles for {sub} {speed}')
            for rep in numbers:
                split = 'test' if rep == numbers[-1] else 'val' if rep == numbers[-2] else 'train'
                end, segment = -1, 0
                for row in reps[rep]:
                    a, b = row['start_frame'], row['stop_frame_exclusive']
                    if a > end:
                        segment += 1
                    if (a < 0 or a < end or row['segment'] != segment or row['split'] != split
                            or not 60 <= b-a <= 300 or not a < row['left_strike_frame'] < b
                            or not .4 <= (row['right_off_frame']-a)/(b-a) <= .85
                            or row['windows'] < 1):
                        raise ValueError(f'Invalid cycle or split for {sub} {speed} Rep{rep} frame {a}')
                    end = b
                    counts[split] += 1
    if counts != {'train': 368, 'val': 130, 'test': 124}:
        raise ValueError(f'Unexpected Baetens v1 cycle counts: {counts}')
    return plan


def subjects(csv_path):
    """Return the 14 paired participants in numerical order."""
    return list(_plan(csv_path))


def _signals(root, meta, cycles):
    key = meta['trial']
    n, m = int(meta['emg_samples']), int(meta['gon_samples'])
    if (any(c['status'] != meta['status'] for c in cycles)
            or int(meta['emg_hz']) != EMG_HZ or int(meta['gon_hz']) != GON_HZ
            or n != 10*m or meta['angle_unit'] != 'deg' or meta['angular_velocity_unit'] != 'deg/s'):
        raise ValueError(f'Unexpected metadata for {key}')
    emg_path, gon_path = _signal_files(root, meta)
    for name, path in [('emg', emg_path), ('gon', gon_path)]:
        if zlib.crc32(path.read_bytes()) != int(meta[f'{name}_crc32'], 16):
            raise ValueError(f'CRC32 mismatch: {path}')
    emg = _matrix(emg_path, EMG_HEADER, n)
    gon = _matrix(gon_path, GON_HEADER, m)
    for cycle in cycles:
        a, b = cycle['start_frame'], cycle['stop_frame_exclusive']
        if (b > m or not np.isfinite(gon[a:b, [KNEE, DX]]).all()
                or not np.isfinite(emg[10*a:10*b]).all() or np.ptp(gon[a:b, KNEE]) < 30):
            raise ValueError(f'Invalid retained cycle for {key} at frame {a}')
    return emg[:, EMG_COLUMNS], gon[:, KNEE]


def _segment(emg, angle, cycles):
    """Filter one contiguous range. Frame indices are relative to the original Rep."""
    a, b = cycles[0]['start_frame'], cycles[-1]['stop_frame_exclusive']
    # Keep 200 ms of history and 200 ms of padding on both sides at 20 ms ticks.
    frames = np.arange(a+40+a%2, b-20+1, 2, dtype=np.int64)
    for row in cycles:
        count = np.count_nonzero((frames >= row['start_frame']) & (frames < row['stop_frame_exclusive']))
        if count != row['windows'] or not count:
            raise ValueError(f"Wrong window count at frame {row['start_frame']}")
    labels = frames-a
    starts = 20*labels-400
    native = sosfiltfilt(BANDPASS, emg[10*a:10*b], axis=0)
    signal = resample_poly(native, 2, 1, axis=0, window=('kaiser', 5.0), padtype='constant')
    velocity = savgol_filter(np.deg2rad(angle[a:b]), 21, 3, deriv=1, delta=.01)
    if (starts[0] < 400 or starts[-1]+400 > len(signal)-400
            or labels[0] < 10 or labels[-1] >= len(velocity)-10):
        raise ValueError('Incomplete support for EMG window or SG21 derivative')
    windows = np.lib.stride_tricks.sliding_window_view(signal, 400, axis=0)[starts]
    block = {'x': np.ascontiguousarray(windows, dtype=np.float32),
             'features': extract_amplitude_features(signal, starts, 400).astype(np.float32),
             'y': velocity[labels].astype(np.float32), 'time': frames/GON_HZ,
             'frame': frames, 'rep': np.full_like(frames, cycles[0]['rep'])}
    if not all(np.isfinite(values).all() for values in block.values()):
        raise ValueError('Nonfinite Baetens window or label')
    return block


def load_splits(root, csv_path, subject, splits):
    """Load only requested Reps. Concatenate windows in Rep and frame order."""
    root, splits = Path(root).resolve(), tuple(splits)
    if not splits or len(set(splits)) != len(splits) or set(splits)-set(SPLITS):
        raise ValueError('Expected distinct Baetens splits from train, val, test')
    if subject not in COHORT:
        raise ValueError(f'{subject} is outside the Baetens cohort')
    plan = _plan(csv_path)[subject]
    records = _trials(root)
    result = {split: {} for split in splits}
    for speed, reps in plan.items():
        available = {int(row['rep']): row for row in records.values()
                     if f"Subject{row['subject']}" == subject and row['speed'].lower() == speed}
        if set(available) != set(reps):
            raise ValueError(f'Manifest and split Reps differ for {subject} {speed}')
        blocks = {split: [] for split in splits}
        for rep, cycles in sorted(reps.items()):
            split = cycles[0]['split']
            if split not in blocks:
                continue
            emg, angle = _signals(root, available[rep], cycles)
            for _, run in groupby(cycles, key=lambda c: c['segment']):
                blocks[split].append(_segment(emg, angle, list(run)))
        for split, parts in blocks.items():
            result[split][speed] = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return result


def load_subject(root, csv_path, subject, split):
    return load_splits(root, csv_path, subject, (split,))[split]
