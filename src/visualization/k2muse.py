"""K2MUSE level walking on the original angle, EMG and event clocks."""

import csv
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from .data import natural_key
from .gait import COORDINATES, COORDINATE_NAMES, IK_HZ, GaitTrial, angle_derivative, zero_triplets
from ..preprocessing.k2muse import EMG_HEADER, _path, iter_trials, load_trial


SPEEDS = {'Slow': 0.5, 'Normal': 1.0, 'Fast': 1.5}
SPEED_LABELS = {name: f'{name} · {speed:.1f} m/s' for name, speed in SPEEDS.items()}
CHANNELS = tuple(EMG_HEADER[2:])
KNEE_CHANNELS = (4, 5, 6, 7, 8)
KNEE_MUSCLES = dict(zip(KNEE_CHANNELS, ('RF', 'VL', 'VM', 'BF', 'ST')))
VELOCITY_METHODS = {'sg21': 'Savitzky–Golay 21 点三阶直接求导', 'gradient': '二阶精度差分'}


def channel_label(index, original_name):
    """Label zero-based K2MUSE channels without changing the source muscle names."""
    return f'CH{index+1} {KNEE_MUSCLES.get(index, original_name)}'


def _trial_path(root, row):
    """Virtual selection key for the viewer. Signals are located by trials.csv."""
    subject, speed, trial_id = row['subject'], row['speed'], row['trial_id']
    if (not re.fullmatch(r'P[0-9]+', subject) or not re.fullmatch(r'[A-Za-z0-9_-]+', trial_id)
            or speed not in SPEEDS or float(row['speed_m_s']) != SPEEDS[speed]
            or row['condition'] != 'Ideal' or row['mode'] != 'LG_0'):
        raise ValueError(f'Invalid K2MUSE trial metadata: {trial_id}')
    return root / subject / speed / trial_id


def _signal_files(root, row):
    files = [_path(root, row[key]) for key in ('emg_path', 'ik_path', 'events_path')]
    if any(path.name != row['trial_id'] + '.csv' or path.relative_to(root).parts[0] != row['subject']
           for path in files) or len(set(files)) != 3:
        raise ValueError(f"Mismatched K2MUSE files: {row['trial_id']}")
    return files


def discover_k2muse(root):
    """List paired trials by subject, walking speed and trial number."""
    root = Path(root).resolve()
    if not _path(root, 'trials.csv').is_file():
        return []
    paths = []
    for row in iter_trials(root):
        path = _trial_path(root, row)
        if all(file.is_file() for file in _signal_files(root, row)):
            paths.append(path)
    return sorted(paths, key=lambda p: (natural_key(p.parts[-3]), SPEEDS[p.parts[-2]], natural_key(p.name)))


def _lookup(path, key, value):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row[key] == value]
    if len(rows) != 1:
        raise ValueError(f'{path}: expected one row for {key}={value}')
    return rows[0]


def angular_velocity(time, angles, method='sg21'):
    """Return rad/s for six interleaved right/left angles in radians.

    Operate on one trial or preassigned split. Only centred SG estimates are
    retained, so missing frames and split boundaries cannot leak across windows.
    """
    if method not in VELOCITY_METHODS:
        raise ValueError(f'未知的 K2MUSE 角速度计算方法 {method}')
    return angle_derivative(time, angles, method, zero_triplets(angles))


def gait_cycles(events, begin, end):
    """Use consecutive ipsilateral strikes and one strictly interior foot off."""
    cycles = {'Right': [], 'Left': []}
    for side in cycles:
        strikes = sorted((e['index'], e['time']) for e in events if e['event'] == f'{side}_Foot_Strike')
        offs = [e['time'] for e in events if e['event'] == f'{side}_Foot_Off']
        for (i, start), (j, stop) in zip(strikes, strikes[1:]):
            if j != i + 1 or not begin <= start < stop <= end:
                continue
            inside = [off for off in offs if start < off < stop]
            if len(inside) == 1:
                cycles[side].append((start, inside[0], stop))
    return cycles


def signal_notes(emg, angles):
    """Report long strings of exact zeros and extreme ankle values without editing samples."""
    notes = []
    for name, values in zip(CHANNELS, emg.T):
        edges = np.flatnonzero(np.diff(values == 0, prepend=False, append=False))
        if len(edges):
            longest = int((edges[1::2] - edges[::2]).max())
            if longest >= 2000:
                notes.append(f'{name} 连续零值最长 {longest/2000:.2f} 秒')
    for side, values in zip(('右', '左'), angles[:, 4:6].T):
        count = np.count_nonzero(np.abs(values) > np.pi/2)
        if count:
            notes.append(f'{side}踝角度有 {count} 帧绝对值超过 90°')
    return notes


@dataclass(kw_only=True)
class K2MuseTrial(GaitTrial):
    knee_channels = KNEE_CHANNELS
    unsmoothed_method = 'gradient'
    leg_lengths: tuple
    events: list
    gait_cycles: dict
    velocity_method: str = 'sg21'

    def set_velocity_method(self, method):
        if method != self.velocity_method:
            self.velocity = angular_velocity(self.time, self.angles, method)
            self.velocity_method = method

    @property
    def velocity_source(self):
        label = VELOCITY_METHODS[self.velocity_method]
        edge = '，有效段两端各留空 10 帧' if self.velocity_method == 'sg21' else ''
        return f'{IK_HZ} Hz 关节角，{label}{edge}'

    def channel_label(self, index):
        return channel_label(index, self.channel_names[index])

    @property
    def paired_channels(self):
        """Pair by muscle label, keeping right and left channels next to one another."""
        left = {name[3:]: i for i, name in enumerate(self.channel_names) if name.startswith('LT ')}
        return [channel for i, name in enumerate(self.channel_names)
                if name.startswith('RT ') and name[3:] in left for channel in (i, left[name[3:]])]

    @property
    def title(self):
        row = self.metadata
        return (f"{row['subject']} / Level Ground / {row['speed']} "
                f"{float(row['speed_m_s']):.1f} m/s / Trial{int(row['trial']):02d}")


def load_k2muse(path, velocity_method='sg21'):
    path = Path(path)
    root = path.parents[2].resolve()
    data = load_trial(root, path.name)
    row = data['metadata']
    key = _trial_path(root, row)
    if key.parts[-3:] != path.parts[-3:]:
        raise ValueError(f'K2MUSE subject or speed mismatch: {path}')
    files = _signal_files(root, row)
    channels = _path(root, 'channels.csv')
    participants = _path(root, 'ParticipantInformation.csv')
    channel_set = _lookup(channels, 'channel_set', row['channel_set'])
    names = tuple(channel_set[name] for name in CHANNELS)
    participant = _lookup(participants, 'subject', row['subject'])
    lengths = tuple(float(participant[f'leg_length_{side}_source']) / 1000 for side in ('r', 'l'))
    if not all(names) or not all(np.isfinite(length) and length > 0 for length in lengths):
        raise ValueError(f'Invalid K2MUSE muscle names or leg lengths: {path}')

    emg_time, emg = data['emg_time_s'], data['emg_uv']
    ik_time = data['ik_time_s']
    if not len(emg_time):
        raise ValueError('K2MUSE trial has no EMG samples')
    overlap = (ik_time >= emg_time[0]) & (ik_time <= emg_time[-1])
    time = ik_time[overlap]
    if len(time) < 2:
        raise ValueError('Insufficient common K2MUSE angle and EMG time range')
    indices = [data['angle_columns'].index(name) for name in COORDINATES]
    angles = np.deg2rad(data['angles_deg'][:, indices][overlap])
    velocity = angular_velocity(time, angles, velocity_method)
    # The source reader validates the 20:1 relation and a shared zero origin.
    frame_emg = emg[np.flatnonzero(overlap) * 20]
    events = data['events']
    notes = signal_notes(emg[:np.searchsorted(emg_time, time[-1], side='right')], angles)
    notes.extend([f"前后周期按右脚着地定位，{float(row['event_cutoff_s']):g} 秒起标注完整周期",
                  '同侧髋膝踝同时为零时隐藏该腿，角速度在连续有效段内计算'])
    return K2MuseTrial(
        key, time, frame_emg, COORDINATES, angles, velocity, None, row, notes,
        dataset='K2MUSE', channels=CHANNELS, channel_names=names, coordinate_names=COORDINATE_NAMES,
        raw=(emg_time, emg), raw_unit='μV', emg_unit='μV', processed_available=False,
        source_files=[root / 'trials.csv', root / 'dataset_config.json', channels, participants, *files],
        time_label='Time (s)', leg_lengths=lengths, events=events,
        gait_cycles=gait_cycles(events, time[0], time[-1]), velocity_method=velocity_method,
    )
