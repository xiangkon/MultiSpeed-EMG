"""Read one K2MUSE walking trial without filtering, resampling or filling gaps.

The CSV layout resembles ULTra-MoCap. Its upper-limb training code expects
different muscles, voltage units and joint coordinates.
"""
import csv
import json
from pathlib import Path, PureWindowsPath

import numpy as np


EMG_HEADER = ['Frame', 'Sub Frame'] + [f'IM EMG{i}' for i in range(1, 14)]
EVENT_HEADER = ['event', 'index', 'time', 'frame']
TRIAL_FIELDS = {'trial_id', 'subject', 'condition', 'mode', 'speed_m_s', 'trial',
                'emg_path', 'ik_path', 'events_path', 'emg_samples', 'ik_samples'}


def _path(root, relative):
    name = PureWindowsPath(relative)
    if not relative or name.anchor or '..' in name.parts:
        raise ValueError(f'Invalid K2MUSE relative path: {relative!r}')
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Path escapes K2MUSE directory: {relative!r}')
    return path


def iter_trials(root):
    """Yield metadata rows as strings in trials.csv order, without reading signals."""
    root = Path(root).resolve()
    with _path(root, 'trials.csv').open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not TRIAL_FIELDS.issubset(reader.fieldnames or ()):
            raise ValueError('Incomplete K2MUSE trials.csv header')
        seen = set()
        for row in reader:
            key = row['trial_id']
            if not key or key in seen or None in row or None in row.values():
                raise ValueError(f'Invalid or duplicate trial at line {reader.line_num}')
            seen.add(key)
            yield row


def _read_matrix(path, header, count):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        if next(csv.reader(stream), None) != header:
            raise ValueError(f'Unexpected header: {path}')
        if count == 0:
            if any(line.strip() for line in stream):
                raise ValueError(f'Expected a header-only file: {path}')
            return np.empty((0, len(header)))
        data = np.loadtxt(stream, delimiter=',', comments=None, ndmin=2)
    if data.shape != (count, len(header)) or np.isinf(data).any():
        raise ValueError(f'Unexpected shape or infinite values: {path}')
    return data


def _read_events(path):
    events = []
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        if next(reader, None) != EVENT_HEADER:
            raise ValueError(f'Unexpected event header: {path}')
        for event, index, time, frame in reader:
            index, time, frame = int(index), float(time), float(frame)
            if not event or index < 1 or np.isinf(time) or np.isinf(frame):
                raise ValueError(f'Invalid event at {path}:{reader.line_num}')
            events.append(dict(event=event, index=index, time=time, frame=frame))
    return events


def load_trial(root, trial_id):
    """Load sample-major arrays in µV and degrees, keeping both clocks in seconds.

    Events retain the source frame and time (seconds), including missing values.
    """
    root = Path(root).resolve()
    row = next((r for r in iter_trials(root) if r['trial_id'] == trial_id), None)
    if row is None:
        raise KeyError(f'Unknown K2MUSE trial: {trial_id}')
    with _path(root, 'dataset_config.json').open(encoding='utf-8-sig') as stream:
        columns = json.load(stream)['angle_columns']
    emg = _read_matrix(_path(root, row['emg_path']), EMG_HEADER, int(row['emg_samples']))
    ik = _read_matrix(_path(root, row['ik_path']), ['time', *columns], int(row['ik_samples']))
    samples = np.arange(len(emg))
    if not (np.array_equal(emg[:, 0], samples // 20 + 1)
            and np.array_equal(emg[:, 1], samples % 20)):
        raise ValueError(f'Invalid 2000 Hz EMG frame/subframe clock: {trial_id}')
    if not np.allclose(ik[:, 0], np.arange(len(ik)) / 100, rtol=0, atol=1e-8):
        raise ValueError(f'Invalid 100 Hz angle clock: {trial_id}')
    return {'metadata': row, 'emg_time_s': samples / 2000, 'emg_uv': emg[:, 2:],
            'emg_columns': EMG_HEADER[2:], 'ik_time_s': ik[:, 0], 'angles_deg': ik[:, 1:],
            'angle_columns': columns, 'events': _read_events(_path(root, row['events_path']))}
