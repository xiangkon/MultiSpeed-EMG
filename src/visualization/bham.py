"""Synchronous 3 kHz BHaM elbow recordings, grouped by instrument setting."""
import json
from pathlib import Path

import numpy as np

from .data import Trial, read_csv


SPEEDS = {'60degps': '60°/s', '120degps': '120°/s', 'Metronome': 'Metronome'}
MUSCLES = {'BIC': '肱二头肌', 'TRIlong': '肱三头肌长头'}


def joint_path(path):
    return path.parents[1] / 'JointAngles' / path.name


def discover_bham(root):
    paths = []
    for subject in sorted(Path(root).resolve().glob('B[0-9][0-9][0-9]')):
        for speed in SPEEDS:
            if (subject.name == 'B030') != (speed == 'Metronome'):
                continue
            path = subject / 'Elbow Flexion' / 'EMG' / f'{subject.name}_ElbowFlexion_{speed}.csv'
            if path.is_file() and joint_path(path).is_file():
                paths.append(path)
    return paths


def bham_key(path):
    return path.parts[-4], path.parts[-3], SPEEDS[path.stem.rsplit('_', 1)[-1]]


def select_bham(paths, subject, speed):
    if not paths:
        raise ValueError('没有完整的 BHaM_2026 肌电和关节 CSV 文件对')
    subject = (subject or bham_key(paths[0])[0]).upper()
    if subject.isdigit():
        subject = f'B{int(subject):03d}'
    for path in paths:
        person, _, label = bham_key(path)
        tag = path.stem.rsplit('_', 1)[-1]
        if person == subject and (not speed or speed.lower() in
                                  (label.lower(), tag.lower(), tag.removesuffix('degps'))):
            return path
    raise ValueError(f'没有配对记录：{subject} / {speed}。B001–B029 可选 60、120，B030 仅有 Metronome')


class BhamTrial(Trial):
    smoothed = False

    def set_smoothing(self, enabled):
        if enabled and not self.processed_available:
            raise ValueError('缺少 BHaM 预处理结果')
        if self.processed_available:
            self.angles, self.velocity = self.filtered_joints if enabled else self.raw_joints
        self.smoothed = enabled

    @property
    def title(self):
        return ' / '.join(bham_key(self.path))

    @property
    def available_signals(self):
        return 'angle', 'velocity', 'both'

    def display_samples(self, values):
        """Break plotted lines at gaps without changing the playback samples."""
        gaps = self.metadata['gap_indices']
        if not len(gaps):
            return self.time, values
        return (np.insert(self.time, gaps, self.time[gaps] - .5 / 3000),
                np.insert(values, gaps, np.nan, axis=0))


def load_bham(path, *, use_processed=True):
    path = Path(path).resolve()
    subject, _, speed = bham_key(path)
    joint = joint_path(path)
    names, time, samples = read_csv(path)
    fields, jt, values = read_csv(joint)
    keys = ('Frame', 'Sub Frame', 'Trial')
    channels = tuple(c for c in MUSCLES if c in names[3:])
    if names[:3] != keys or not channels:
        raise ValueError(f'{path}: 需要帧号、试次及 BIC 或 TRIlong 通道')
    if fields[:3] != keys or set(fields[3:]) != {'Position', 'Velocity'}:
        raise ValueError(f'{joint}: 关节列名无效')
    if not np.array_equal(time, jt) or not np.array_equal(samples[:, :3], values[:, :3]):
        raise ValueError(f'{path.name}: 两组数据的时间、帧号或试次不一致')
    frame, subframe, trial = samples[:, :3].T
    if (not np.allclose(time * 3000, frame * 30 + subframe, rtol=0, atol=1e-6)
            or np.any(samples[:, :3] % 1) or np.any((subframe < 0) | (subframe >= 30))
            or np.any(np.diff(trial) < 0)):
        raise ValueError(f'{path.name}: 3000 Hz 帧时钟或试次编号无效')
    gaps = np.flatnonzero(np.diff(time) > 1.5 / 3000) + 1
    starts = np.r_[0, np.flatnonzero(np.diff(trial)) + 1]
    notes = []
    if speed == 'Metronome':
        notes.append('B030 按节拍器运动，测力臂未连接，关节通道仅供核查')
    if subject == 'B007':
        notes.append('B007 有重测记录，标注试次与波形周期不完全对应')
    if len(gaps):
        notes.append(f'时间轴有 {len(gaps)} 处间断，曲线断开显示')
    missing = [name for name in MUSCLES if name not in channels]
    if missing:
        notes.append('缺少肌电通道 ' + ', '.join(missing))
    notes.append('原始时间轴，角速度取自 Velocity，竖虚线为试次分界')
    emg = samples[:, [names.index(c) for c in channels]]
    data = BhamTrial(
        path=path, time=time, emg=emg, raw=(time, emg), processed_available=False,
        coordinates=('elbow_flexion',), coordinate_names={'elbow_flexion': 'Elbow'},
        angles=np.deg2rad(values[:, [fields.index('Position')]]),
        velocity=np.deg2rad(values[:, [fields.index('Velocity')]]), torque=None,
        metadata=dict(speed=speed, gap_indices=gaps, trial_starts=starts,
                      trial_ids=trial[starts].astype(int)), notes=notes,
        channels=channels, channel_names=tuple(MUSCLES[c] for c in channels),
        dataset='BHaM_2026', raw_unit='V', emg_unit='V', time_label='Recording time (s)',
        source_files=[path, joint])
    if use_processed:
        load_processed(data)
    return data


def load_processed(data):
    from ..preprocessing.bham import settings
    from ..preprocessing.emg import sha256

    config = settings()
    folder = data.path.parents[3] / 'processed' / config['method_version']
    if not folder.exists():
        data.notes.append('未找到预处理目录，显示原始信号')
        return
    manifest = folder / 'manifest.json'
    info = json.loads(manifest.read_text(encoding='utf-8'))
    path = folder / data.path.parts[-4] / data.path.name
    record = info['records'][data.path.stem]
    if (config != info['config'] or record['csv_sha256'] != sha256(path)
            or record['source_sha256'] != [sha256(p) for p in data.source_files]):
        raise ValueError(f'{path}: 预处理配置或数据与生成记录不一致')
    names, time, values = read_csv(path)
    expected = ('Position', 'Velocity', *(c + '_uV' for c in data.channels))
    if names != expected or not np.array_equal(time, data.time):
        raise ValueError(f'{path}: 预处理列名或时间轴不匹配')
    scale = np.array([record['p95_uV'][c] for c in data.channels])
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError(f'{path}: 无效的 P95')
    data.raw_joints = data.angles, data.velocity
    data.filtered_joints = np.deg2rad(values[:, :1]), np.deg2rad(values[:, 1:2])
    data.emg = values[:, 2:] / scale
    data.processed = data.time, data.emg
    data.processed_available = True
    data.emg_unit = 'Envelope / P95'
    data.metadata.update(preprocessing=config, p95_uV=record['p95_uV'])
    data.source_files.extend((path, manifest))
    data.set_smoothing(True)
    data.notes.append('肌电包络按受试者、通道跨速度 P95 归一化，仅供显示')
