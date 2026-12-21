"""Read ULTra-MoCap without borrowing Quesada units, clocks or body geometry."""
import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .data import Trial, natural_key, read_csv
from ..preprocessing.ultra_emg import read_emg, OUTPUT_HEADER
from ..preprocessing.ultra_emg import NORMALIZED_SUFFIX


CHANNELS = ('IM EMG4', 'IM EMG5', 'IM EMG6')
CHANNEL_NAMES = ('肱二头肌', '肱三头肌', '三角肌')
COORDINATES = ('arm_flex_r', 'arm_add_r', 'arm_rot_r', 'elbow_flex_r',
               'pro_sup_r', 'wrist_flex_r', 'wrist_dev_r')
COORDINATE_NAMES = dict(zip(COORDINATES, ('右肩屈伸', '右肩内收', '右肩旋转', '右肘屈伸',
                                        '右前臂旋前/旋后', '右腕屈伸', '右腕偏移')))
ARM_MARKERS = ('RSHO', 'RHME', 'RHLE', 'RRAD', 'RULN', 'RMCM')
REFERENCE_MARKERS = ('HEAD', 'C7', 'LSHO', 'LASI', 'RASI', 'LKNE', 'RKNE',
                     'LLAN', 'RLAN', 'LTOE', 'RTOE')


def input_paths(path):
    path = Path(path)
    return {folder: path.parent / folder / (path.name + suffix)
            for folder, suffix in [('EMG', '.csv'), ('Processed IK', '.csv'),
                                   ('Raw IK', '.mot'), ('Raw Marker', '.trc')]}


def discover_ultra(root):
    root = Path(root).resolve()
    candidates = [p.parent.parent / p.stem for p in root.glob('P[0-9][0-9]/*/Processed IK/*.csv')]
    return sorted((p for p in candidates if all(f.is_file() for f in input_paths(p).values())),
                  key=natural_key)


def unpaired_emg(root):
    root = Path(root).resolve()
    return [p for p in sorted(root.glob('P[0-9][0-9]/*/EMG/*.csv'), key=natural_key)
            if not p.stem.endswith(('_envelope', NORMALIZED_SUFFIX))
            and not all(f.is_file() for f in input_paths(p.parent.parent / p.stem).values())]


def read_ik(csv_path, mot_path):
    names, times, values = read_csv(csv_path)
    if len(times) < 3 or not np.allclose(np.diff(times), .01, rtol=.001, atol=1e-8):
        raise ValueError(f'{csv_path}: IK 时间轴不是均匀 100 Hz')
    if not all(n in names for n in COORDINATES):
        raise ValueError(f'{csv_path}: 缺少右上肢坐标')
    with Path(mot_path).open(encoding='utf-8-sig') as stream:
        header = []
        for line in stream:
            header.append(line.strip())
            if line.strip() == 'endheader':
                break
        if 'inDegrees=yes' not in header:
            raise ValueError(f'{mot_path}: 未确认 inDegrees=yes')
        mot_names = tuple(stream.readline().split())
        mot = np.loadtxt(stream, ndmin=2)
    columns = [names.index(n) for n in COORDINATES]
    mot_columns = [mot_names.index(n) for n in COORDINATES]
    if (mot.shape[0] != len(times) or not np.isfinite(mot).all()
            or not np.allclose(mot[:, 0], times, atol=1e-8, rtol=0)
            or not np.allclose(mot[:, mot_columns], values[:, columns], atol=1e-7, rtol=1e-8)):
        raise ValueError(f'{csv_path}: Processed IK 与 Raw IK 的时间/右侧角度不一致')
    angles = np.deg2rad(values[:, columns])
    velocity = np.gradient(angles, times, axis=0, edge_order=2)
    return times, angles, velocity


def read_markers(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream, delimiter='\t')
        header = [next(reader) for _ in range(5)]
    units = dict(zip(header[1], header[2]))
    if units.get('Units') not in ('mm', 'm') or float(units['DataRate']) != 100:
        raise ValueError(f'{path}: 未支持的标记单位或采样率')
    names = [n.strip() for n in header[3][2::3]]
    if not all(n in names for n in ARM_MARKERS):
        raise ValueError(f'{path}: 缺少右上肢标记')
    selected = [n for n in ARM_MARKERS + REFERENCE_MARKERS if n in names]
    usecols = [0, 1] + [2 + 3*names.index(n) + j for n in selected for j in range(3)]
    values = np.genfromtxt(path, delimiter='\t', skip_header=5, usecols=usecols, ndmin=2,
                          filling_values=np.nan)
    time = values[:, 1]
    if (len(time) < 2 or not np.isfinite(values[:, :2]).all() or np.isinf(values).any()
            or np.any(np.diff(time) <= 0) or np.any(np.diff(values[:, 0]) != 1)
            or not np.allclose(np.diff(time), .01, rtol=.001, atol=1e-8)):
        raise ValueError(f'{path}: 标记帧号或时间轴无效')
    factor = .001 if units['Units'] == 'mm' else 1.
    markers = {n: values[:, 2+3*i:5+3*i] * factor for i, n in enumerate(selected)}
    # Display X/-Z/Y, with source Y as vertical. No inferred global orientation.
    return time, {n: xyz[:, [0, 2, 1]] * [1, -1, 1] for n, xyz in markers.items()}


def interpolate_markers(time, values, target):
    """Only interpolate adjacent valid observations; never bridge marker gaps."""
    right = np.searchsorted(time, target).clip(0, len(time)-1)
    left = np.maximum(right-1, 0)
    exact = np.isclose(time[right], target, rtol=0, atol=1e-8)
    result = np.full((len(target), 3), np.nan)
    result[exact] = values[right[exact]]
    valid = (~exact & (target >= time[0]) & (target <= time[-1])
             & np.isfinite(values[left]).all(axis=1) & np.isfinite(values[right]).all(axis=1))
    fraction = ((target[valid]-time[left[valid]]) / (time[right[valid]]-time[left[valid]]))[:, None]
    result[valid] = values[left[valid]] * (1-fraction) + values[right[valid]] * fraction
    return result


@dataclass
class UltraTrial(Trial):
    markers: dict = field(default_factory=dict)


def load_ultra(path, processed_root=None):
    path = Path(path).resolve()
    files = input_paths(path)
    clock, relative_time, raw = read_emg(files['EMG'], {'samples_per_frame': 20, 'sample_rate_hz': 2000})
    raw_time = relative_time + (clock[0, 0]-1)/100 + clock[0, 1]/2000
    ik_time, angles, velocity = read_ik(files['Processed IK'], files['Raw IK'])
    marker_time, markers = read_markers(files['Raw Marker'])
    source_files = list(files.values())
    processed_unit = 'μV（未做 MVC 归一化）'
    if processed_root is None:
        processed_path = files['EMG'].with_stem(path.name + '_envelope')
    else:
        base = Path(processed_root).resolve() / path.parts[-3] / path.parts[-2] / 'EMG'
        processed_path = base / (path.name + '_envelope.csv')
        if not processed_path.is_file():
            legacy = base / (path.name + '.csv')
            if legacy.is_file():
                processed_path = legacy
                processed_unit = 'V（旧版包络，未做 MVC 归一化）'
    normalized_path = processed_path.with_name(path.name + NORMALIZED_SUFFIX + '.csv')
    if normalized_path.is_file():
        processed_path = normalized_path
        processed_unit = 'P95 归一化值（受试者内屈肘全数据，无量纲）'
    processed = None
    notes = ['角速度由完整 100 Hz IK 角度二阶数值求导；无力矩数据。',
             '按原帧号和文件时间戳显示；未估计硬件滞后或时钟漂移。']
    if processed_path.is_file():
        with processed_path.open(encoding='utf-8-sig') as stream:
            if stream.readline().strip() != OUTPUT_HEADER:
                raise ValueError(f'{processed_path}: 无效的包络表头')
            saved = np.loadtxt(stream, delimiter=',', ndmin=2)
        if (saved.shape != (len(clock), 6) or not np.isfinite(saved).all()
                or not np.array_equal(saved[:, :2], clock)
                or not np.allclose(saved[:, 2], relative_time, rtol=0, atol=1e-9)):
            raise ValueError(f'{processed_path}: 包络与原始 EMG 的帧号/时间不一致')
        processed = (raw_time, saved[:, 3:])
        source_files.append(processed_path)
    else:
        notes.append(f'未找到包络：{processed_path}；仅提供原始肌电。')
    begin = max(raw_time[0], ik_time[0], marker_time[0])
    end = min(raw_time[-1], ik_time[-1], marker_time[-1])
    mask = (ik_time >= begin) & (ik_time <= end)
    time = ik_time[mask]
    if len(time) < 2:
        raise ValueError('EMG、IK 与标记没有足够的共同时间范围')
    ends = [raw_time[-1], ik_time[-1], marker_time[-1]]
    if max(ends)-min(ends) > .02 or begin > max(0., ik_time[0])+.01:
        notes.append(f'记录范围不一致：EMG {raw_time[0]:.3f}–{raw_time[-1]:.3f}s，'
                     f'IK {ik_time[0]:.3f}–{ik_time[-1]:.3f}s，标记 {marker_time[0]:.3f}–{marker_time[-1]:.3f}s；仅显示交集。')
    display_markers = {n: interpolate_markers(marker_time, xyz, time) for n, xyz in markers.items()}
    missing = sum(not np.isfinite(display_markers[n]).all() for n in ARM_MARKERS)
    if missing:
        notes.append(f'{missing} 个右上肢标记存在缺失段，动画断开显示，不跨缺口插值。')
    source = processed[1] if processed is not None else raw
    emg = np.column_stack([np.interp(time, raw_time, col) for col in source.T])
    return UltraTrial(path, time, emg, COORDINATES, angles[mask], velocity[mask], None, {}, notes,
                      raw=(raw_time, raw), dataset='ULTra-MoCap', channels=CHANNELS,
                      channel_names=CHANNEL_NAMES, coordinate_names=COORDINATE_NAMES,
                      processed=processed, processed_available=processed is not None,
                      emg_unit=processed_unit, source_files=source_files,
                      markers=display_markers)


class MarkerMotion:
    label = '实测标记连线 · 非 OpenSim 关节重建'
    note = '肩/手取皮肤标记；肘/腕取成对标记中点；缺失段断开显示。'

    def __init__(self, trial):
        self.trial = trial
        points = np.stack([self.pose(i) for i in range(len(trial.time))])
        if not np.isfinite(points).any():
            raise ValueError('右上肢标记全部缺失，无法显示运动')
        self.scene_points = points.reshape(-1, 3)

    def pose(self, index):
        m = self.trial.markers
        return np.array([m['RSHO'][index], (m['RHME'][index]+m['RHLE'][index])/2,
                         (m['RRAD'][index]+m['RULN'][index])/2, m['RMCM'][index]])

    def reference(self):
        markers = self.trial.markers
        chains = {}
        for key, names in {'shoulders': ('LSHO', 'RSHO'), 'spine': ('HEAD', 'C7'),
                           'left_torso': ('LSHO', 'LASI'), 'right_torso': ('RSHO', 'RASI'),
                           'hips': ('LASI', 'RASI'), 'left_leg': ('LASI', 'LKNE', 'LLAN', 'LTOE'),
                           'right_leg': ('RASI', 'RKNE', 'RLAN', 'RTOE')}.items():
            if all(n in markers for n in names):
                points = np.array([markers[n][0] for n in names])
                if np.isfinite(points).all():
                    chains[key] = points
        return chains, np.empty((0, 3))
