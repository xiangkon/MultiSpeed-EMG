"""Trial01 right-knee decoding. All numerical processing stays inside each split."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, savgol_filter, sosfiltfilt

from src.motion_decoding.features import extract_amplitude_features
from src.preprocessing.emg import sha256
from src.preprocessing.k2muse import load_trial


SPEEDS = ('slow', 'normal', 'fast')
SPLITS = ('train', 'val', 'test')
CHANNELS = tuple(f'IM EMG{i}' for i in range(5, 10))
MUSCLES = ('RT RECTUS FEM.', 'RT VLO', 'RT VMO', 'RT BICEPS FEM.', 'RT SEMITEND.')
BOUNDARIES = ('start_s', 'train_end_exclusive_s', 'val_end_exclusive_s', 'stop_exclusive_s')
BANDPASS = butter(4, (20, 450), fs=2000, btype='bandpass', output='sos')


def _main_rows(csv_path):
    rows = {}
    with Path(csv_path).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['proposed_main'] == '0':
                continue
            subject, speed = row['subject'], row['speed'].lower()
            trial = f'{subject}_LevelGround_{speed.title()}_Ideal_Trial01'
            group = rows.setdefault(subject, {})
            if (row['proposed_main'] != '1' or speed not in SPEEDS or speed in group
                    or row['trial_id'] != trial):
                raise ValueError(f'Invalid or duplicate Trial01 QC row for {subject} {speed}')
            group[speed] = row
    if len(rows) != 19 or 'P01' in rows or any(set(group) != set(SPEEDS) for group in rows.values()):
        raise ValueError('Expected 19 paired main-analysis subjects with three Trial01 speeds')
    return rows


def subjects(csv_path):
    """Return the sorted main cohort from the fixed Trial01 QC table."""
    return sorted(_main_rows(csv_path))


def _channel_sets(root):
    config = json.loads((root / 'dataset_config.json').read_text(encoding='utf-8-sig'))
    emg, angles = config['emg'], config['angles']
    if (emg['unit'] != 'uV' or emg['sample_rate_hz'] != 2000
            or tuple(emg['columns'][4:9]) != CHANNELS or angles['sample_rate_hz'] != 100
            or angles['unit'] != 'deg' or angles['column_source']['knee_flexion_r'] != ['RKneeAngles', 1]):
        raise ValueError('Unexpected K2MUSE units, clocks or channels')
    with (root / 'channels.csv').open(encoding='utf-8-sig', newline='') as stream:
        return {r['channel_set'] for r in csv.DictReader(stream)
                if tuple(r[c] for c in CHANNELS) == MUSCLES}


def _check_trial(root, row, trial, channel_sets):
    meta = trial['metadata']
    key = row['trial_id']
    speed_index = SPEEDS.index(row['speed'].lower())
    if (meta['subject'] != row['subject'] or meta['speed'] != row['speed']
            or int(meta['trial']) != 1 or meta['condition'] != 'Ideal' or meta['mode'] != 'LG_0'
            or float(meta['slope_deg']) != 0 or float(meta['speed_m_s']) != (speed_index+1)/2
            or float(meta['event_cutoff_s']) != 7 + 2*speed_index
            or float(meta['event_cutoff_s']) != float(row['cutoff_s'])
            or meta['channel_set'] not in channel_sets or tuple(trial['emg_columns'][4:9]) != CHANNELS):
        raise ValueError(f'Unexpected trial metadata or channel mapping for {key}')
    # load_trial has already checked that these relative paths stay inside root.
    for kind in ('emg', 'ik', 'events'):
        if sha256(root / meta[f'{kind}_path']) != meta[f'{kind}_sha256']:
            raise ValueError(f'{key} {kind} SHA-256 mismatch')


def _bounds_ms(row, trial):
    """Reconcile the QC table against consecutive right foot strikes, to the recorded ms."""
    cutoff = float(row['cutoff_s'])
    stop = min(trial['emg_time_s'][-1], trial['ik_time_s'][-1])
    strikes = sorted((e['index'], round(e['time']*1000)) for e in trial['events']
                     if e['event'] == 'Right_Foot_Strike' and cutoff <= e['time'] <= stop)
    offs = [e['time']*1000 for e in trial['events'] if e['event'] == 'Right_Foot_Off']
    first, last = int(row['first_cycle']), int(row['last_cycle'])
    counts = [int(row[f'{s}_cycles']) for s in SPLITS]
    if (len(strikes) != int(row['cycles_initial']) + 1 or not 1 < first <= last < len(strikes)-1
            or min(counts) < 1 or sum(counts) != int(row['cycles_kept'])
            or last-first+1 != sum(counts)):
        raise ValueError(f"Invalid cycle counts for {row['trial_id']}")
    kept = strikes[first-1:last+1]
    for (i, a), (j, b) in zip(kept, kept[1:]):
        if j != i+1 or b <= a or sum(a < off < b for off in offs) != 1:
            raise ValueError(f"Invalid right gait cycle for {row['trial_id']}")
    bounds = [kept[i][1] for i in np.cumsum([0, *counts])]
    if any(float(row[field]) != ms/1000 for field, ms in zip(BOUNDARIES, bounds)):
        raise ValueError(f"QC boundary differs from right foot strike for {row['trial_id']}")
    return bounds


def _segment(trial, start_ms, stop_ms, expected):
    # Integer clock arithmetic keeps [start, stop) exact even between 100 Hz frames.
    a, b = 2*start_ms, 2*stop_ms
    lo, hi = (start_ms+9)//10, (stop_ms+9)//10
    raw = trial['emg_uv'][a:b, 4:9]
    columns = trial['angle_columns']
    knee = trial['angles_deg'][lo:hi, columns.index('knee_flexion_r')]
    ankle = trial['angles_deg'][lo:hi, columns.index('ankle_dorsiflexion_r')]
    if (not np.isfinite(raw).all() or not np.isfinite(knee).all() or not np.isfinite(ankle).all()
            or np.any((knee == 0) & (ankle == 0)) or np.any(np.abs(np.diff(knee)) > 6)):
        raise ValueError('Invalid signal inside a retained K2MUSE segment')

    # Global 20 ms ticks, 200 ms of context and 200 ms at both filter edges.
    ticks = np.arange((start_ms+400+19)//20, (stop_ms-200)//20+1, dtype=np.int64)
    if not len(ticks) or len(ticks) != expected:
        raise ValueError(f'Window count mismatch: expected {expected}, got {len(ticks)}')
    starts = 40*ticks - a - 400
    labels = 2*ticks - lo
    if (starts[0] < 400 or starts[-1]+400 > len(raw)-400
            or labels[0] < 10 or labels[-1] >= len(knee)-10):
        raise ValueError('Incomplete filter or derivative support')
    filtered = sosfiltfilt(BANDPASS, raw, axis=0)
    velocity = savgol_filter(np.deg2rad(knee), 21, 3, deriv=1, delta=.01)
    windows = np.lib.stride_tricks.sliding_window_view(filtered, 400, axis=0)[starts]
    return {'x': np.ascontiguousarray(windows, dtype=np.float32),
            'features': extract_amplitude_features(filtered, starts, 400).astype(np.float32),
            'y': velocity[labels].astype(np.float32), 'time': ticks/50}


def load_splits(root, csv_path, subject, splits):
    """Load each trial once for all requested splits. Features are RMS, MAV, WL by CH5–9."""
    root = Path(root)
    splits = tuple(splits)
    if not splits or len(set(splits)) != len(splits) or set(splits) - set(SPLITS):
        raise ValueError('Expected distinct K2MUSE splits from train, val, test')
    rows = _main_rows(csv_path)
    if subject not in rows:
        raise ValueError(f'{subject} is outside the K2MUSE main cohort')
    channel_sets = _channel_sets(root)
    result = {split: {} for split in splits}
    for speed in SPEEDS:
        row = rows[subject][speed]
        trial = load_trial(root, row['trial_id'])
        _check_trial(root, row, trial, channel_sets)
        bounds = _bounds_ms(row, trial)
        for split in splits:
            i = SPLITS.index(split)
            result[split][speed] = _segment(trial, bounds[i], bounds[i+1], int(row[f'{split}_windows']))
    return result


def load_subject(root, csv_path, subject, split):
    """Return speed-indexed waveforms in µV, features, signed rad/s and seconds."""
    return load_splits(root, csv_path, subject, (split,))[split]
