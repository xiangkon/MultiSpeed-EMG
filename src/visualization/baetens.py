"""Baetens-2026 level walking, paired by the local trial manifest."""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import natural_key
from .gait import COORDINATES, COORDINATE_NAMES, GaitTrial, angle_derivative


SPEEDS = ('Slow', 'Normal', 'Fast')
EMG_HZ, GON_HZ = 1000, 100
EMG_HEADER = ('tibialis anterior', 'gastrocnemius medialis', 'gastrocnemius lateralis',
              'vastus medialis', 'vastus lateralis', 'rectus femoris', 'semitendinosus', 'biceps femoris')
MUSCLES = ('TA', 'GM', 'GL', 'VM', 'VL', 'RF', 'ST', 'BF')
GON_HEADER = tuple(f'{side}{joint}Angle{derivative}{axis}' for derivative in ('', 'D')
                   for side in 'LR' for joint in ('Ankle', 'Knee', 'Hip') for axis in 'XYZ')
# The shared gait scene consumes hip, knee and ankle in right/left pairs.
ANGLE_COLUMNS = tuple(f'{side}{joint}AngleX' for joint in ('Hip', 'Knee', 'Ankle') for side in 'RL')
VELOCITY_COLUMNS = tuple(name.replace('AngleX', 'AngleDX') for name in ANGLE_COLUMNS)
MANIFEST = 'trial_manifest.csv'


def _trials(root):
    """Map virtual SubjectN/speed/RepN keys to eligible rows without reading waveforms."""
    with (root / MANIFEST).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'subject', 'speed', 'rep', 'trial', 'status', 'emg_file', 'gon_file',
                    'emg_hz', 'gon_hz', 'emg_samples', 'gon_samples'}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f'{MANIFEST} 缺少 Baetens-2026 试次字段')
        rows = {}
        for row in reader:
            if row['status'] not in ('included', 'replacement'):
                continue
            subject, speed, rep = row['subject'], row['speed'], row['rep']
            trial_id = f'Subj{subject} - Rec1 - {speed} level walking - Rep{rep}'
            if (None in row.values() or not subject.isdigit() or not rep.isdigit()
                    or speed not in SPEEDS or row['trial'] != trial_id):
                raise ValueError(f'{MANIFEST} 第 {reader.line_num} 行的试次标识无效')
            key = root / f'Subject{subject}' / speed / f'Rep{rep}'
            if key in rows:
                raise ValueError(f'{MANIFEST} 中有重复试次 {trial_id}')
            rows[key] = row
        return rows


def _signal_files(root, row):
    emg, gon = ((root / row[key]).resolve() for key in ('emg_file', 'gon_file'))
    if (not emg.is_relative_to(root) or emg.parent != gon.parent
            or emg.name != row['trial'] + ' - EMG.csv'
            or gon.name != row['trial'] + ' - GON_features.csv'):
        raise ValueError(f"Baetens-2026 文件配对错误 {row['trial']}")
    return emg, gon


def discover_baetens(root):
    root = Path(root).resolve()
    if not (root / MANIFEST).is_file():
        return []
    paths = [path for path, row in _trials(root).items()
             if all(file.is_file() for file in _signal_files(root, row))]
    return sorted(paths, key=lambda p: (natural_key(p.parts[-3]), SPEEDS.index(p.parent.name), natural_key(p.name)))


def _matrix(path, header, count):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        if next(csv.reader(stream), None) != list(header):
            raise ValueError(f'{path} 通道名或顺序与预期不符')
        # Empty GON fields, including the last row of DX, are missing samples.
        if header == GON_HEADER:
            data = np.genfromtxt(stream, delimiter=',', comments=None, ndmin=2, loose=False)
        else:
            data = np.loadtxt(stream, delimiter=',', comments=None, ndmin=2)
    if data.shape != (count, len(header)) or np.isinf(data).any():
        raise ValueError(f'{path} 数据形状与清单不符或存在无穷值')
    return data


@dataclass(kw_only=True)
class BaetensTrial(GaitTrial):
    knee_channels = (3, 4, 5, 6, 7)
    unsmoothed_method = 'source'
    source_velocity: np.ndarray
    velocity_method: str = 'source'

    def channel_label(self, index):
        return f'CH{index+1} {MUSCLES[index]}'

    @property
    def title(self):
        return super().title + (' (replacement)' if self.metadata['status'] == 'replacement' else '')

    def set_velocity_method(self, method):
        if method not in ('source', 'sg21'):
            raise ValueError('Baetens-2026 角速度可选 source 或 sg21')
        if method != self.velocity_method:
            self.velocity = (self.source_velocity if method == 'source'
                             else angle_derivative(self.time, self.angles, method))
            self.velocity_method = method

    @property
    def velocity_source(self):
        if self.velocity_method == 'source':
            return 'GON_features.csv 原始 AngleDX，100 Hz，°/s'
        return 'GON AngleX，100 Hz，Savitzky–Golay 21 点三阶求导，有效段两端各留空 10 帧'


def load_baetens(path):
    path = Path(path).resolve()
    root = path.parents[2]
    row = _trials(root).get(path)
    if row is None:
        raise ValueError(f'Baetens-2026 清单中没有可用试次 {path}')
    emg_path, gon_path = _signal_files(root, row)
    n_emg, n_gon = int(row['emg_samples']), int(row['gon_samples'])
    if (float(row['emg_hz']) != EMG_HZ or float(row['gon_hz']) != GON_HZ
            or n_gon < 2 or n_emg != n_gon * (EMG_HZ // GON_HZ)):
        raise ValueError(f'{path} 需要 1000 Hz 肌电、100 Hz 运动学及 10:1 样本数')
    if row.get('angle_unit', 'deg') != 'deg' or row.get('angular_velocity_unit', 'deg/s') != 'deg/s':
        raise ValueError(f'{path} 运动学单位应为 deg 和 deg/s')
    emg = _matrix(emg_path, EMG_HEADER, n_emg)
    gon = _matrix(gon_path, GON_HEADER, n_gon)
    angles = np.deg2rad(gon[:, [GON_HEADER.index(name) for name in ANGLE_COLUMNS]])
    velocity = np.deg2rad(gon[:, [GON_HEADER.index(name) for name in VELOCITY_COLUMNS]])
    right, left = np.isfinite(velocity[:, 2:4]).mean(axis=0)
    notes = [f'原始膝角速度有效率 右 {right:.1%} / 左 {left:.1%}', '两文件首样本对齐为 0 秒',
             '肌电侧别与幅值单位未标明', '缺失角度时隐藏该侧下肢']
    if row['status'] == 'replacement':
        notes.insert(0, '清单替补试次')
    return BaetensTrial(
        path, np.arange(n_gon)/GON_HZ, emg[::EMG_HZ//GON_HZ], COORDINATES, angles, velocity, None,
        dict(row, trial_id=row['trial']), notes, dataset='Baetens-2026', source_velocity=velocity,
        channels=tuple(f'CH{i+1}' for i in range(len(EMG_HEADER))), channel_names=EMG_HEADER,
        coordinate_names=COORDINATE_NAMES, raw=(np.arange(n_emg)/EMG_HZ, emg),
        raw_unit='unverified', emg_unit='unverified', processed_available=False,
        source_files=[root / MANIFEST, emg_path, gon_path], time_label='Time (s)',
    )
