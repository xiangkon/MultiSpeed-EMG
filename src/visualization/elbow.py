"""Adapter for versioned zero-load Elbow-EMG-IMU preprocessing exports."""

import csv
import json
from pathlib import Path

import numpy as np

from .data import Trial, natural_key
from ..preprocessing.elbow_emg_imu import CHANNELS, read_emg


DATASET = 'Elbow-EMG-IMU'
DEFAULT_VERSION = Path('processed/0.0kg/v3')
REQUIRED = ('emg_uv.npz', 'kinematics_100hz.csv', 'cycles.csv')
COORDINATES = ('elbow_flexion', 'wrist_proxy')
COORDINATE_NAMES = {'elbow_flexion': '候选肘屈伸', 'wrist_proxy': '腕部姿态代理'}
CHANNEL_NAMES = ('肱二头肌', '肱肌', '肱桡肌', '肱三头肌')
SPEEDS = ('slow', 'normal', 'fast')


def discover_elbow(root):
    root = Path(root).resolve()
    version = root
    if not (version / 'manifest.json').is_file():
        version = root / DEFAULT_VERSION
        if not (version / 'manifest.json').is_file():
            version = version.with_name('v2')
    if not (version / 'manifest.json').is_file():
        return []
    return [path for path in sorted(version.glob('S[1-6]'), key=lambda path: natural_key(path.name))
            if path.is_dir() and all((path / name).is_file() for name in REQUIRED)]


class ElbowTrial(Trial):
    @property
    def title(self):
        return f'{self.path.name} / 0.0kg / {self.path.parent.name}'

    def raw_emg(self):
        if not self.raw_available:
            raise ValueError('当前目录没有可配对的原始 BIOPAC MAT 文件')
        if self.raw is None:
            values = read_emg(self.metadata['raw_emg_source'])
            time = self.processed[0]
            if values.shape != (len(time), len(self.channels)):
                raise ValueError('原始 MAT 与派生肌电样本数不一致')
            self.raw = time, values
        return self.raw


def load_elbow(path):
    path = Path(path).resolve()
    manifest_path = path.parent / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest['nominal_load_condition'] != '0.0kg' or manifest['emg']['output_unit'] != 'uV':
        raise ValueError('查看器需要 0.0kg、以 μV 保存的预处理结果')
    record = manifest['trials'][path.name]
    alignment = record['alignment']
    offset = float(alignment['overall']['emg_minus_imu_lag_seconds'])
    if not np.isfinite(offset):
        raise ValueError('候选 EMG–IMU 偏移无效')
    emg_path, kinematics_path, cycles_path = (path / name for name in REQUIRED)
    with np.load(emg_path, allow_pickle=False) as data:
        native_time = data['time_s']
        envelope, bandpass = data['envelope_uv'], data['bandpass_uv']
        if (data['sample_rate_hz'].item() != 2000 or tuple(data['channels']) != CHANNELS
                or native_time.ndim != 1 or len(native_time) < 2
                or not np.allclose(np.diff(native_time), 1 / 2000)
                or envelope.shape != (len(native_time), len(CHANNELS))
                or bandpass.shape != envelope.shape
                or not np.isfinite(envelope).all() or not np.isfinite(bandpass).all()):
            raise ValueError(f'{emg_path}: 肌电通道、幅值或时间轴无效')

    kinematics = np.genfromtxt(kinematics_path, names=True, delimiter=',', ndmin=1)
    imu_time = kinematics['imu_time_s']
    if len(imu_time) < 2 or not np.allclose(np.diff(imu_time), 1 / 100):
        raise ValueError(f'{kinematics_path}: 缺少连续的 100 Hz IMU 时间轴')
    # Manifest convention: t_EMG = t_IMU + offset. Display both on the IMU clock.
    emg_time = native_time - offset
    overlap = (imu_time >= emg_time[0]) & (imu_time <= emg_time[-1])
    time = imu_time[overlap]
    if len(time) < 2:
        raise ValueError('候选对齐范围内缺少共同时间点')
    paired_time = kinematics['emg_time_candidate_s'][overlap]
    if not np.allclose(paired_time, time + offset, atol=1e-7, rtol=0):
        raise ValueError('清单偏移与运动学文件中的候选 EMG 时间不一致')
    valid = kinematics['imu_clock_valid'][overlap] == 1
    angles, velocity = (
        np.column_stack([kinematics[column][overlap] for column in columns])
        for columns in [
            ('elbow_flexion_candidate_deg', 'wrist_flexion_proxy_deg'),
            ('elbow_flexion_candidate_velocity_rad_s', 'wrist_flexion_proxy_velocity_rad_s'),
        ]
    )
    angles[~valid] = np.nan
    velocity[~valid] = np.nan
    if not np.isfinite(angles[:, 0]).any():
        raise ValueError('共同时间范围内没有可绘制的候选肘角度')

    spans = []
    with cycles_path.open(encoding='utf-8', newline='') as stream:
        for cycle in csv.DictReader(stream):
            speed = cycle['protocol_speed']
            start, stop = (float(cycle[key]) for key in
                           ('cycle_start_seconds', 'cycle_stop_exclusive_seconds'))
            if speed not in SPEEDS or not np.isfinite([start, stop]).all() or stop <= start:
                raise ValueError(f'{cycles_path}: 周期范围或速度标签无效')
            if start < time[-1] and stop > time[0]:
                spans.append((max(start, time[0]), min(stop, time[-1]), speed))
    raw_source = path.parents[3] / record['sources']['emg']['path'] if len(path.parents) > 3 else None
    raw_available = raw_source is not None and raw_source.is_file()
    sources = [manifest_path, emg_path, kinematics_path, cycles_path]
    if raw_available:
        sources.append(raw_source)
    heat = np.column_stack([np.interp(time, emg_time, values) for values in envelope.T])
    notes = [
        f'候选对齐：EMG 时间 = IMU 时间 {offset:+.2f} s，缺少共同触发',
        '屈伸角及角速度为 IMU 估计，缺失区间断开显示',
    ]
    angle_lowpass = manifest['kinematics'].get('joint_angle_lowpass')
    if angle_lowpass:
        notes.append(f'关节角度追加 {angle_lowpass["cutoff_hz"]:.1f} Hz 零相位低通，角速度由滤波后角度求导')
    return ElbowTrial(
        path, time, heat, COORDINATES, np.deg2rad(angles), velocity, None,
        {'raw_emg_source': raw_source, 'alignment': alignment, 'angle_lowpass': angle_lowpass}, notes,
        dataset=DATASET, channels=CHANNELS, channel_names=CHANNEL_NAMES,
        coordinate_names=COORDINATE_NAMES, processed=(emg_time, envelope), emg_unit='μV',
        source_files=sources, raw_unit='μV', raw_available=raw_available,
        bandpass=(emg_time, bandpass), cycle_spans=spans, time_label='IMU 时间 (s)',
    )
