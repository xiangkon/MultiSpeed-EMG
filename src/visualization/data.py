"""Quesada CSV loading with explicit time alignment and lazy raw EMG."""
from dataclasses import dataclass, field
import json
from pathlib import Path
import re

import numpy as np


PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = PROJECT / 'datasets' / 'Quesada'
CHANNELS = ('DELTAnt', 'DELTMed', 'DELTPost', 'PECT', 'LATI', 'TRILong',
            'TRILat', 'TRIMed', 'BICLong', 'BICShort', 'BRA', 'BRD')
CHANNEL_NAMES = ('三角肌前束', '三角肌中束', '三角肌后束', '胸大肌', '背阔肌',
                 '肱三头肌长头', '肱三头肌外侧头', '肱三头肌内侧头',
                 '肱二头肌长头', '肱二头肌短头', '肱肌', '肱桡肌')
COORDINATES = ('elv_angle', 'shoulder_elv', 'shoulder_rot', 'elbow_flexion',
               'pro_sup', 'deviation', 'flexion')
COORDINATE_NAMES = {'elv_angle': '肩抬举平面角', 'shoulder_elv': '肩屈伸',
                    'shoulder_rot': '肩旋转', 'elbow_flexion': '肘屈伸',
                    'pro_sup': '前臂旋前/旋后', 'deviation': '腕偏移', 'flexion': '腕屈伸'}


def natural_key(value):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r'(\d+)', str(value))]


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        columns = tuple(s.strip() for s in stream.readline().strip().split(','))
    if not columns or columns[0].lower() != 'time' or len(set(columns)) != len(columns):
        raise ValueError(f'{path}: 无效或重复的列名')
    array = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    if array.shape[1] != len(columns) or len(array) < 2:
        raise ValueError(f'{path}: 数据形状与表头不一致或样本不足')
    if not np.isfinite(array).all() or np.any(np.diff(array[:, 0]) <= 0):
        raise ValueError(f'{path}: 存在非有限值或非递增时间戳')
    return columns[1:], array[:, 0], array[:, 1:]


def discover(root, dataset='quesada'):
    """Discover complete trials using the selected dataset layout."""
    if dataset == 'bham':
        from .bham import discover_bham
        return discover_bham(root)
    if dataset == 'ultra':
        from .ultra import discover_ultra
        return discover_ultra(root)
    if dataset == 'elbow':
        from .elbow import discover_elbow
        return discover_elbow(root)
    if dataset == 'k2muse':
        from .k2muse import discover_k2muse
        return discover_k2muse(root)
    if dataset == 'baetens':
        from .baetens import discover_baetens
        return discover_baetens(root)
    root = Path(root).resolve()
    required = {'emgFilt.csv', 'emgRaw.csv', 'humanPositions.csv',
                'humanVelocities.csv', 'muscleTorque.csv'}
    trials = []
    for subject in sorted(root.glob('S*'), key=lambda p: natural_key(p.name)):
        for condition in ('SJ', 'MJ'):
            for trial in sorted((subject / condition).glob('*'), key=lambda p: natural_key(p.name)):
                if trial.is_dir() and all((trial / name).is_file() for name in required):
                    trials.append(trial)
    return trials


@dataclass
class Trial:
    path: Path
    time: np.ndarray
    emg: np.ndarray
    coordinates: tuple
    angles: np.ndarray
    velocity: np.ndarray
    torque: np.ndarray | None
    metadata: dict
    notes: list = field(default_factory=list)
    raw: tuple | None = None
    filtered2000: tuple | None = None
    dataset: str = 'Quesada'
    channels: tuple = CHANNELS
    channel_names: tuple = CHANNEL_NAMES
    coordinate_names: dict = field(default_factory=lambda: COORDINATE_NAMES.copy())
    processed: tuple | None = None
    processed_available: bool = True
    emg_unit: str = 'MVC 归一化值'
    source_files: list = field(default_factory=list)
    raw_unit: str = '幅值单位待核实'
    raw_available: bool = True
    bandpass: tuple | None = None
    cycle_spans: list = field(default_factory=list)
    time_label: str = '时间 (s)'

    @property
    def default_coordinates(self):
        preferred = ('arm_flex_r', 'elbow_flex_r') if self.dataset == 'ULTra-MoCap' else ('shoulder_elv', 'elbow_flexion')
        return [n for n in preferred if n in self.coordinates]

    @property
    def available_signals(self):
        return ('angle', 'velocity') if self.torque is None else ('angle', 'velocity', 'torque')

    def processed_emg(self):
        if not self.processed_available:
            raise ValueError('当前试验缺少处理后肌电，请先运行预处理或选择原始肌电')
        return self.processed if self.processed is not None else (self.time, self.emg)

    @property
    def title(self):
        return ' / '.join(self.path.parts[-3:])

    def raw_emg(self):
        if self.raw is None:
            names, t, values = read_csv(self.path / 'emgRaw.csv')
            if names != CHANNELS:
                raise ValueError('原始肌电通道与预期不一致')
            self.raw = (t, values)
        return self.raw

    def emg2000(self):
        """Load the independently processed 2 kHz envelope without time/gain fitting."""
        if self.filtered2000 is None:
            names, t, values = read_csv(self.path / 'emgFilt2000.csv')
            if names != CHANNELS:
                raise ValueError('2000 Hz 处理后肌电通道与预期不一致')
            if not np.allclose(np.diff(t), .0005, rtol=.001, atol=1e-10):
                raise ValueError('emgFilt2000.csv 时间步与 2000 Hz 不符')
            if t[0] > self.time[0]+1e-8 or t[-1] < self.time[-1]-1e-8:
                raise ValueError('2000 Hz 处理后肌电未覆盖当前 100 Hz 共同时间范围')
            self.filtered2000 = (t, values)
        return self.filtered2000


def load_trial(path, dataset='quesada', processed_root=None):
    if dataset == 'bham':
        from .bham import load_bham
        return load_bham(path)
    if dataset == 'ultra':
        from .ultra import load_ultra
        return load_ultra(path, processed_root)
    if dataset == 'elbow':
        from .elbow import load_elbow
        return load_elbow(path)
    if dataset == 'k2muse':
        from .k2muse import load_k2muse
        return load_k2muse(path)
    if dataset == 'baetens':
        from .baetens import load_baetens
        return load_baetens(path)
    path = Path(path).resolve()
    channels, emg_time, emg = read_csv(path / 'emgFilt.csv')
    if channels != CHANNELS:
        raise ValueError('处理后肌电通道与预期不一致')
    tables = [read_csv(path / name) for name in
              ('humanPositions.csv', 'humanVelocities.csv', 'muscleTorque.csv')]
    names = tables[0][0]
    expected = ('elbow_flexion',) if path.parent.name == 'SJ' else COORDINATES
    if names != expected or any(table[0] != names for table in tables):
        raise ValueError('运动学/力矩坐标列与任务条件不一致')
    begin = max(emg_time[0], *(table[1][0] for table in tables))
    end = min(emg_time[-1], *(table[1][-1] for table in tables))
    mask = (emg_time >= begin) & (emg_time <= end)
    t = emg_time[mask]
    if len(t) < 2:
        raise ValueError('运动与肌电没有足够的共同时间范围')
    aligned, notes = [], []
    for name, source_t, values in tables:
        if source_t.shape == t.shape and np.allclose(source_t, t, atol=1e-8, rtol=0):
            aligned.append(values)
        else:
            aligned.append(np.column_stack([np.interp(t, source_t, column) for column in values.T]))
            notes.append('运动数据按时间戳线性插值到肌电时间轴，仅在共同范围显示')
    if len(t) != len(emg_time):
        notes.append('已限制为四类数据的共同时间范围')
    subject = path.parents[1]
    metadata = json.loads((subject / f'{subject.name}.json').read_text(encoding='utf-8'))
    return Trial(path, t, emg[mask], names, *aligned, metadata, list(dict.fromkeys(notes)))
