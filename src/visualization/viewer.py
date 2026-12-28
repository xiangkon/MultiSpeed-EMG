"""Tk desktop viewer, headless preview, and explicit read-only input checks."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np

from .data import PROJECT, discover, load_trial, natural_key
from .gait import GaitTrial
from .motion import create_motion
from .plotting import SynchronizedPlot, configure_fonts, window_limits


DATASETS = {'quesada': 'Quesada', 'ultra': 'ULTra-MoCap', 'elbow': 'Elbow-EMG-IMU',
            'k2muse': 'K2MUSE', 'baetens': 'Baetens-2026', 'bham': 'BHaM_2026'}
GAIT_DATASETS = ('k2muse', 'baetens')
DUAL_SIGNALS = (*GAIT_DATASETS, 'bham')
EMG_MODES = {'处理后肌电': 'processed', '原始肌电': 'raw', '带通肌电': 'bandpass', '肌电热图': 'heat'}
MOTION_VIEWS = {'角度': ('angle', False), '角速度': ('velocity', False), '力矩': ('torque', False),
                '角度 + 角速度': ('both', False),
                '七自由度角度': ('angle', True), '七自由度角速度': ('velocity', True),
                '七自由度力矩': ('torque', True)}
GAIT_WINDOWS = {'full': '全程', '5': '5 秒流动', '10': '10 秒流动'}


def motion_views(trial):
    return [label for label, (signal, all_seven) in MOTION_VIEWS.items()
            if signal in trial.available_signals and (not all_seven or len(trial.coordinates) == 7)]


def trial_key(path, dataset):
    if dataset == 'bham':
        from .bham import bham_key
        return bham_key(path)
    if dataset == 'k2muse':
        from .k2muse import SPEED_LABELS
        return path.parts[-3], SPEED_LABELS[path.parent.name], path.name.rsplit('_', 1)[-1]
    return (path.name, '0.0kg', path.parent.name) if dataset == 'elbow' else path.parts[-3:]


def default_channels(trial):
    if isinstance(trial, GaitTrial):
        return list(trial.knee_channels)
    return list(range(len(trial.channels)))


def export_snapshot(plot, root=None):
    """Create a new immutable-by-default snapshot directory and its metadata."""
    import matplotlib
    now = datetime.now(ZoneInfo('Asia/Shanghai'))
    trial = plot.trial
    if root is None:
        root = PROJECT / 'outputs' / trial.dataset / 'visualization'
    stem = trial.metadata['trial_id'] if trial.dataset == 'K2MUSE' else trial.title.replace(' / ', '_')
    if trial.dataset == 'BHaM_2026':
        stem = trial.path.stem
    name = stem + '_' + now.strftime('%Y%m%d_%H%M%S')
    root = Path(root).resolve()
    directory = root / name
    suffix = 0
    while True:
        try:
            directory.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            suffix += 1
            directory = root / f'{name}_{suffix:03d}'
    plot.save(directory / 'overview.png')
    manifest = {'created_at': now.isoformat(), 'timezone': 'Asia/Shanghai',
                    'input_trial': str(trial.path),
                    'motion': plot.motion.label,
                    'motion_assumptions': plot.motion.note,
                    'notes': trial.notes,
                    'current_time_s': float(trial.time[plot.index]), 'index': plot.index,
                    'time_range_s': list(map(float, plot.axes[0].get_xlim())),
                    'dataset': trial.dataset, 'channels': [trial.channels[c] for c in plot.channels],
                    'display': plot.settings, 'command': sys.argv,
                    'python': platform.python_version(), 'numpy': np.__version__,
                    'matplotlib': matplotlib.__version__, 'output': str(directory),
                    'files': {'overview.png': '当前时刻及所选时间范围的查看器截图'}}
    manifest['input_files'] = {str(p): {'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns}
                               for p in (trial.source_files or list(trial.path.glob('*.csv')))}
    manifest['source_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in Path(__file__).parent.glob('*.py')}
    for command, key in [(['git', 'rev-parse', 'HEAD'], 'git_commit'),
                         (['git', 'status', '--porcelain'], 'git_status')]:
        try:
            result = subprocess.run(command, cwd=PROJECT, capture_output=True, text=True, timeout=10)
            manifest[key] = result.stdout.strip() if result.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            manifest[key] = None
    (directory / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return directory


class Viewer:
    def __init__(self, root, library, trial_path, backend='auto', channels=None,
                 mode='processed', output=None, dataset='quesada', processed_root=None,
                 velocity_method=None):
        import tkinter as tk
        from tkinter import ttk
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        self.root, self.library, self.backend = root, Path(library).resolve(), backend
        self.dataset, self.processed_root = dataset, processed_root
        self.output = Path(output if output is not None else
                           PROJECT / 'outputs' / DATASETS[dataset] / 'visualization').resolve()
        self.paths = discover(self.library, dataset)
        self.libraries = {}
        self.channels = channels
        self.playing, self.job, self.slider_busy = False, None, False
        self.plot = None
        self.index = 0
        root.title(f'{DATASETS[dataset]} · 运动与 EMG 查看器')
        root.geometry(f'{min(1600, root.winfo_screenwidth()-70)}x{min(1020, root.winfo_screenheight()-90)}')
        root.minsize(1120, 760)
        root.configure(background='#f4f7fa')
        root.columnconfigure(0, weight=1)
        root.rowconfigure(3, weight=1)
        style = ttk.Style(root)
        if 'clam' in style.theme_names():
            style.theme_use('clam')
        style.configure('TLabel', font=('Microsoft YaHei UI', 9))
        style.configure('TButton', font=('Microsoft YaHei UI', 9), padding=(8, 4))
        header = ttk.Frame(root, padding=(10, 8))
        header.grid(row=0, column=0, sticky='ew')
        self.dataset_name = tk.StringVar(value=DATASETS[dataset])
        self.dataset_box = ttk.Combobox(header, textvariable=self.dataset_name, values=list(DATASETS.values()),
                                        width=16, state='readonly')
        self.dataset_box.pack(side='left')
        self.dataset_box.bind('<<ComboboxSelected>>', self.switch_dataset)
        ttk.Button(header, text='目录…', command=self.open_library, width=0).pack(side='left', padx=4)
        self.subject, self.condition, self.trial_name = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.boxes, self.labels = [], []
        for title, variable, width in [('受试者', self.subject, 6), ('条件', self.condition, 6),
                                       ('试验', self.trial_name, 8)]:
            label = ttk.Label(header, text=title)
            label.pack(side='left', padx=(8, 4))
            self.labels.append(label)
            box = ttk.Combobox(header, textvariable=variable, width=width, state='readonly')
            box.pack(side='left')
            box.bind('<<ComboboxSelected>>', self.choose)
            self.boxes.append(box)
        self.overlay2000 = tk.BooleanVar(value=False)
        self.options = ttk.Frame(header)
        self.bham_smooth = tk.BooleanVar(value=True)
        self.bham_button = ttk.Checkbutton(self.options, text='关节平滑', variable=self.bham_smooth,
                                           command=self.rebuild_safe)
        self.overlay_button = ttk.Checkbutton(self.options, text='叠加 2000 Hz 肌电', variable=self.overlay2000,
                                              command=self.toggle_emg2000)
        self.stride_buttons = [ttk.Button(self.options, text=text, width=0, command=lambda d=delta: self.step_stride(d))
                               for text, delta in [('前一周期', -1), ('后一周期', 1)]]
        self.prev_button = ttk.Button(header, text='上一条', width=0, command=lambda: self.step_trial(-1))
        self.prev_button.pack(side='left', padx=4)
        ttk.Button(header, text='下一条', width=0, command=lambda: self.step_trial(1)).pack(side='left')
        self.play_button = ttk.Button(header, text='播放', width=0, command=self.toggle)
        self.play_button.pack(side='left', padx=(8, 4))
        ttk.Button(header, text='导出同步截图', width=0, command=self.export).pack(side='right')
        controls = ttk.Frame(root, padding=(10, 4))
        controls.grid(row=1, column=0, sticky='ew')
        mode_label = next(label for label, value in EMG_MODES.items() if value == mode)
        self.mode = tk.StringVar(value=mode_label)
        self.window = tk.StringVar(value=GAIT_WINDOWS['5'] if dataset in GAIT_DATASETS else '全程')
        self.speed = tk.StringVar(value='1')
        for label, variable, values, callback, width in [
                ('肌电', self.mode, list(EMG_MODES), self.rebuild_safe, 11),
                ('时间窗', self.window, ['全程', '5 秒', '10 秒'], self.reset_range, 10),
                ('倍速', self.speed, ['0.25', '0.5', '1', '2'], self.reset_clock, 5)]:
            ttk.Label(controls, text=label).pack(side='left', padx=(8, 4))
            box = ttk.Combobox(controls, textvariable=variable, values=values, width=width, state='readonly')
            box.pack(side='left')
            box.bind('<<ComboboxSelected>>', callback)
            if label == '肌电':
                self.mode_box = box
            elif label == '时间窗':
                self.window_box = box
        ttk.Button(controls, text='选择肌电通道', command=self.choose_channels).pack(side='left', padx=8)
        ttk.Button(controls, text='选择运动坐标', command=self.choose_coordinates).pack(side='left', padx=4)
        self.motion_signal = tk.StringVar(value='角度 + 角速度' if dataset in DUAL_SIGNALS else '角度')
        ttk.Label(controls, text='运动曲线').pack(side='left', padx=(8, 4))
        self.signal_box = ttk.Combobox(controls, textvariable=self.motion_signal, values=list(MOTION_VIEWS),
                                      state='readonly', width=14)
        self.signal_box.pack(side='left')
        self.signal_box.bind('<<ComboboxSelected>>', self.rebuild_safe)
        self.unified = tk.BooleanVar(value=False)
        ttk.Checkbutton(controls, text='统一肌电纵轴', variable=self.unified,
                        command=self.rebuild_safe).pack(side='left', padx=6)
        self.knee_button = ttk.Button(controls, text='右膝视图', width=0, command=self.show_right_knee)
        self.smoothing = {}
        smooth = dataset == 'k2muse' if velocity_method is None else velocity_method == 'sg21'
        self.smooth_velocity = tk.BooleanVar(value=smooth)
        self.smooth_button = ttk.Checkbutton(controls, text='SG21 平滑求导', variable=self.smooth_velocity,
                                            command=self.rebuild_safe)
        self.info = tk.StringVar()
        ttk.Label(root, textvariable=self.info, padding=(15, 4), wraplength=1500).grid(row=2, column=0, sticky='ew')
        area = ttk.Frame(root)
        area.grid(row=3, column=0, sticky='nsew')
        area.rowconfigure(0, weight=1)
        area.columnconfigure(0, weight=1)
        self.figure = Figure(figsize=(15, 9), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=area)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky='nsew')
        self.reset_button = ttk.Button(area, text='重置视图', command=self.reset_view)
        self.canvas.mpl_connect('draw_event', self.position_scene_controls)
        toolbar = NavigationToolbar2Tk(self.canvas, area, pack_toolbar=False)
        toolbar.grid(row=1, column=0, sticky='ew')
        self.toolbar = toolbar
        self.canvas.mpl_connect('button_press_event', self.click_time)
        playback = ttk.Frame(root, padding=(10, 7))
        playback.grid(row=4, column=0, sticky='ew')
        playback.columnconfigure(3, weight=1)
        ttk.Button(playback, text='−1 帧', command=lambda: self.step_frame(-1)).grid(row=0, column=0, padx=4)
        ttk.Button(playback, text='+1 帧', command=lambda: self.step_frame(1)).grid(row=0, column=1, padx=4)
        self.clock = tk.StringVar()
        ttk.Label(playback, textvariable=self.clock, width=24).grid(row=0, column=2, padx=6)
        self.slider = ttk.Scale(playback, command=self.seek_slider)
        self.slider.grid(row=0, column=3, sticky='ew', padx=5)
        self.status = tk.StringVar(value='点击曲线定位时间；空格播放/暂停，方向键逐帧。')
        ttk.Label(root, textvariable=self.status, padding=(15, 4), wraplength=1500).grid(row=5, column=0, sticky='ew')
        root.bind('<space>', self.key_play)
        root.bind('<Left>', lambda event: self.key_step(event, -1))
        root.bind('<Right>', lambda event: self.key_step(event, 1))
        root.protocol('WM_DELETE_WINDOW', self.close)
        self.load(trial_path)

    def sync_choices(self):
        self.dataset_name.set(DATASETS[self.dataset])
        self.root.title(f'{DATASETS[self.dataset]} · 运动与 EMG 查看器')
        self.labels[1].configure(text='步速' if self.dataset in GAIT_DATASETS
                                 else '动作' if self.dataset in ('ultra', 'bham') else '条件')
        self.labels[2].configure(text='速度' if self.dataset == 'bham' else '试验')
        self.boxes[0].configure(width=11 if self.dataset == 'baetens' else 6)
        self.boxes[1].configure(width={'ultra': 18, 'k2muse': 18, 'baetens': 9, 'bham': 15}.get(self.dataset, 6))
        self.boxes[2].configure(width={'ultra': 29, 'bham': 12}.get(self.dataset, 9))
        subject, condition, trial = trial_key(self.data.path, self.dataset)
        self.subject.set(subject)
        self.condition.set(condition)
        self.trial_name.set(trial)
        keys = [trial_key(path, self.dataset) for path in self.paths]
        conditions = list(dict.fromkeys(key[1] for key in keys if key[0] == subject))
        values = [sorted({key[0] for key in keys}, key=natural_key),
                  conditions if self.dataset in GAIT_DATASETS else sorted(conditions),
                  [key[2] for key in keys if key[:2] == (subject, condition)]]
        for box, choices in zip(self.boxes, values):
            box['values'] = choices

    def load(self, path, *, switching_to=None):
        self.pause()
        dataset = switching_to or self.dataset
        library, backend, processed_root, output = (
            self.libraries[dataset] if switching_to else (self.library, self.backend, self.processed_root, self.output))
        candidate = load_trial(path, dataset, processed_root)
        if dataset == 'bham' and candidate.processed_available:
            candidate.set_smoothing(self.bham_smooth.get())
        motion = create_motion(candidate, backend)
        support = {'processed': candidate.processed_available, 'heat': candidate.processed_available,
                   'raw': candidate.raw_available, 'bandpass': candidate.bandpass is not None}
        available_modes = [label for label, mode in EMG_MODES.items() if support[mode]]
        mode_label = self.mode.get() if not switching_to and self.mode.get() in available_modes else available_modes[0]
        if EMG_MODES[mode_label] == 'raw':
            candidate.raw_emg()
        if switching_to:
            self.smoothing[self.dataset] = self.smooth_velocity.get()
            self.smooth_velocity.set(self.smoothing.get(dataset, dataset == 'k2muse'))
            self.dataset = dataset
            self.library, self.backend, self.processed_root, self.output = library, backend, processed_root, output
            self.channels = None
            self.overlay2000.set(False)
            self.window.set(GAIT_WINDOWS['5'] if dataset in GAIT_DATASETS else '全程')
            self.motion_signal.set('角度 + 角速度' if dataset in DUAL_SIGNALS else '角度')
        self.window_box['values'] = (list(GAIT_WINDOWS.values()) if dataset in GAIT_DATASETS
                                     else ['全程', '5 秒', '10 秒'])
        self.knee_button.pack_forget()
        self.smooth_button.pack_forget()
        if dataset in GAIT_DATASETS:
            self.knee_button.pack(side='left', padx=4)
            self.smooth_button.pack(side='left', padx=4)
        if dataset == 'bham' and self.channels and hasattr(self, 'data'):
            previous = self.data.channels
            selected = [previous[i] for i in self.channels]
            self.channels = (None if len(selected) == len(previous) else
                             [candidate.channels.index(c) for c in selected if c in candidate.channels] or None)
        self.data, self.motion = candidate, motion
        self.index = getattr(motion, 'default_index', 0)
        if self.channels is None or any(c >= len(candidate.channels) for c in self.channels):
            self.channels = default_channels(candidate)
        self.mode_box['values'] = available_modes
        self.mode.set(mode_label)
        has2000 = candidate.dataset == 'Quesada' and (candidate.path / 'emgFilt2000.csv').is_file()
        self.overlay_button.configure(state='normal' if has2000 else 'disabled')
        self.options.pack_forget()
        if dataset in ('quesada', 'k2muse', 'bham'):
            self.options.pack(side='left', before=self.prev_button, padx=4)
        self.bham_button.pack_forget()
        if dataset == 'bham' and candidate.processed_available:
            self.bham_button.pack(side='left')
        self.overlay_button.pack_forget()
        if dataset == 'quesada':
            self.overlay_button.pack(side='left')
        for button in self.stride_buttons:
            button.pack_forget()
            if dataset == 'k2muse':
                button.pack(side='left', padx=2)
                button.configure(state='normal' if motion.cycles['Right'] else 'disabled')
        if not has2000:
            self.overlay2000.set(False)
        if switching_to or dataset not in GAIT_DATASETS or not hasattr(self, 'coordinates'):
            self.coordinates = candidate.default_coordinates
        views = motion_views(candidate)
        self.signal_box['values'] = views
        if self.motion_signal.get() not in views:
            quantity = MOTION_VIEWS[self.motion_signal.get()][0]
            self.motion_signal.set(next((label for label in views if MOTION_VIEWS[label] == (quantity, False)), '角度'))
        self.sync_choices()
        self.slider_busy = True
        self.slider.configure(from_=self.data.time[0], to=self.data.time[-1])
        self.slider_busy = False
        sex = self.data.metadata.get('sex', '?')
        age = self.data.metadata.get('age', '?')
        demographics = {'quesada': f'{sex} / {age} 岁', 'ultra': '右侧上肢 / IK 100 Hz / EMG 2000 Hz',
                        'elbow': 'IMU 100 Hz / EMG 2000 Hz',
                        'bham': '关节与 EMG 3000 Hz',
                        'baetens': '平地 / GON 100 Hz / EMG 1000 Hz',
                        'k2muse': 'Ideal 平地 / 关节角 100 Hz / EMG 2000 Hz'}[self.dataset]
        motion_label = motion.label
        self.info.set(f'{self.data.title}  ·  {demographics}  ·  {len(self.data.time):,} 时间点'
                      f'  ·  {self.data.time[-1]-self.data.time[0]:.2f} 秒  ·  {motion_label}')
        self.rebuild()
        self.status.set('；'.join(self.data.notes) or '上下曲线共享时间范围和水平边界 · 角度/角速度/力矩可切换 · 原始肌电按自身时间戳显示')

    def guarded(self, action):
        from tkinter import messagebox
        try:
            action()
        except Exception as error:
            self.pause()
            self.status.set(str(error))
            messagebox.showerror('无法完成操作', str(error), parent=self.root)
            if hasattr(self, 'data'):
                self.sync_choices()

    def choose(self, event=None):
        paths = [p for p in self.paths if trial_key(p, self.dataset)[0] == self.subject.get()]
        same = [p for p in paths if trial_key(p, self.dataset)[1] == self.condition.get()]
        paths = same or paths
        selected = next((p for p in paths if trial_key(p, self.dataset)[2] == self.trial_name.get()), paths[0])
        self.guarded(lambda: self.load(selected))

    def step_trial(self, delta):
        paths = self.paths if self.dataset == 'elbow' else [
            p for p in self.paths if trial_key(p, self.dataset)[:2] == trial_key(self.data.path, self.dataset)[:2]]
        index = paths.index(self.data.path)
        target = int(np.clip(index+delta, 0, len(paths)-1))
        if target != index:
            self.guarded(lambda: self.load(paths[target]))

    def step_stride(self, delta):
        """Jump between right-foot strikes on the native angle frame clock."""
        if not getattr(self.motion, 'has_events', False):
            return
        self.pause()
        frames = np.searchsorted(self.data.time, [c[0] for c in self.motion.cycles['Right']])
        if not len(frames):
            return
        pos = (np.searchsorted(frames, self.index, side='right') if delta > 0
               else np.searchsorted(frames, self.index) - 1)
        if 0 <= pos < len(frames):
            self.seek(int(frames[pos]), reset_range=True)

    def show_right_knee(self):
        self.coordinates = self.data.default_coordinates
        self.channels = default_channels(self.data)
        self.motion_signal.set('角度 + 角速度')
        self.rebuild_safe()

    def switch_dataset(self, event=None):
        dataset = next(key for key, name in DATASETS.items() if name == self.dataset_name.get())
        if dataset == self.dataset:
            return
        self.libraries[self.dataset] = (self.library, self.backend, self.processed_root, self.output)
        name = DATASETS[dataset]
        self.libraries.setdefault(dataset, (PROJECT / 'datasets' / name, 'auto', None,
                                           PROJECT / 'outputs' / name / 'visualization'))

        def change():
            paths = discover(self.libraries[dataset][0], dataset)
            if not paths:
                raise ValueError(f'{name} 目录没有完整试验')
            path = self.initial_path(paths, dataset)
            previous = self.paths
            self.paths = paths
            try:
                self.load(path, switching_to=dataset)
            except Exception:
                self.paths = previous
                raise
        self.guarded(change)

    @staticmethod
    def initial_path(paths, dataset):
        if dataset in GAIT_DATASETS:
            return next((p for p in paths if p.parent.name == 'Normal'), paths[0])
        if dataset == 'ultra':
            return next((p for p in paths if p.name.endswith('_Normal')), paths[0])
        return paths[0]

    def open_library(self):
        from tkinter import filedialog
        selected = filedialog.askdirectory(title='选择当前数据集根目录', parent=self.root)
        if not selected:
            return
        def change():
            paths = discover(selected, self.dataset)
            if not paths:
                raise ValueError('所选目录没有当前数据集类型的完整试验')
            previous = self.library, self.paths
            self.library, self.paths = Path(selected).resolve(), paths
            try:
                self.load(self.initial_path(paths, self.dataset))
            except Exception:
                self.library, self.paths = previous
                raise
        self.guarded(change)

    def choose_channels(self):
        import tkinter as tk
        from tkinter import ttk, messagebox
        dialog = tk.Toplevel(self.root)
        dialog.title('选择 EMG 通道')
        dialog.transient(self.root)
        variables = [tk.BooleanVar(value=i in self.channels) for i in range(len(self.data.channels))]
        if self.dataset == 'k2muse':
            muscles = dict(zip(self.data.knee_channels, ('股直肌', '股外侧肌', '股内侧肌', '股二头肌', '半腱肌')))
        elif self.dataset == 'baetens':
            muscles = ('胫骨前肌', '腓肠肌内侧头', '腓肠肌外侧头', '股内侧肌', '股外侧肌', '股直肌', '半腱肌', '股二头肌')
        for i, (name, variable) in enumerate(zip(self.data.channels, variables)):
            label = f'{name} · {self.data.channel_names[i]}'
            if self.dataset == 'k2muse':
                label = self.data.channel_label(i)
                if i in muscles:
                    label += f' · 右{muscles[i]}'
            elif self.dataset == 'baetens':
                label = f'{self.data.channel_label(i)} · {muscles[i]}'
            ttk.Checkbutton(dialog, text=label, variable=variable).grid(
                row=i//3, column=i%3, padx=15, pady=8, sticky='w')
        def apply():
            chosen = [i for i, variable in enumerate(variables) if variable.get()]
            if not chosen:
                messagebox.showwarning('通道选择', '至少选择一个通道', parent=dialog)
                return
            if self.dataset == 'k2muse' and set(chosen) == set(self.data.paired_channels):
                chosen = self.data.paired_channels
            self.channels = chosen
            dialog.destroy()
            self.rebuild_safe()
        row = (len(variables)+2)//3
        ttk.Button(dialog, text='全选', command=lambda: [v.set(True) for v in variables]).grid(row=row, column=0, pady=10)
        def select(channels):
            for i, variable in enumerate(variables):
                variable.set(i in channels)
        if self.dataset == 'k2muse':
            for col, (title, prefix) in enumerate([('仅右侧', 'RT '), ('仅左侧', 'LT ')]):
                indices = [i for i, name in enumerate(self.data.channel_names) if name.startswith(prefix)]
                ttk.Button(dialog, text=title, command=lambda ids=indices: select(ids)).grid(row=row+1, column=col)
            ttk.Button(dialog, text='双侧同名肌', command=lambda: select(self.data.paired_channels)).grid(row=row, column=1)
            ttk.Button(dialog, text='右膝 CH5–9', command=lambda: select(default_channels(self.data))).grid(row=row+1, column=2)
        elif self.dataset == 'baetens':
            ttk.Button(dialog, text='膝关节 CH4–8', command=lambda: select(default_channels(self.data))).grid(row=row, column=1)
        else:
            ttk.Button(dialog, text='仅肱二/三头肌', command=lambda: [v.set('肱二' in self.data.channel_names[i] or '肱三' in self.data.channel_names[i]) for i,v in enumerate(variables)]).grid(row=row, column=1)
        ttk.Button(dialog, text='应用', command=apply).grid(row=row, column=2)

    def choose_coordinates(self):
        import tkinter as tk
        from tkinter import ttk, messagebox
        dialog = tk.Toplevel(self.root)
        dialog.title('选择运动坐标')
        dialog.transient(self.root)
        variables = {name: tk.BooleanVar(value=name in self.coordinates) for name in self.data.coordinates}
        for row, (name, variable) in enumerate(variables.items()):
            ttk.Checkbutton(dialog, text=f'{name} · {self.data.coordinate_names[name]}', variable=variable).grid(
                row=row, column=0, padx=20, pady=6, sticky='w')
        def apply():
            chosen = [name for name, variable in variables.items() if variable.get()]
            if not chosen:
                messagebox.showwarning('坐标选择', '至少选择一个运动坐标', parent=dialog)
                return
            self.coordinates = chosen
            # Custom selection exits the all-seven preset but keeps the quantity.
            quantity = MOTION_VIEWS[self.motion_signal.get()][0]
            self.motion_signal.set(next(label for label, value in MOTION_VIEWS.items() if value == (quantity, False)))
            dialog.destroy()
            self.rebuild_safe()
        ttk.Button(dialog, text='应用', command=apply).grid(row=len(variables), column=0, pady=12)

    def rebuild_safe(self, event=None):
        self.pause()
        self.guarded(self.rebuild)

    def toggle_emg2000(self):
        self.pause()
        def change():
            if self.overlay2000.get():
                try:
                    self.data.emg2000()
                except Exception:
                    self.overlay2000.set(False)
                    raise
                self.mode.set('处理后肌电')
            self.rebuild()
        self.guarded(change)

    def rebuild(self):
        if (self.dataset == 'bham' and self.data.processed_available
                and self.data.smoothed != self.bham_smooth.get()):
            self.data.set_smoothing(self.bham_smooth.get())
            self.motion = create_motion(self.data, self.backend)
        if self.dataset in GAIT_DATASETS:
            self.data.set_velocity_method('sg21' if self.smooth_velocity.get() else self.data.unsmoothed_method)
        mode = EMG_MODES.get(self.mode.get(), self.mode.get())
        if mode != 'processed':
            self.overlay2000.set(False)
        if self.overlay2000.get():
            self.data.emg2000()
        signal, all_seven = MOTION_VIEWS[self.motion_signal.get()]
        if signal not in self.data.available_signals:
            raise ValueError(f'当前数据不提供 {signal} 曲线')
        if all_seven and len(self.data.coordinates) != 7:
            raise ValueError('七自由度显示需要七个可用运动坐标')
        coordinates = list(self.data.coordinates) if all_seven else self.coordinates
        previous_range = (self.plot.axes[0].get_xlim()
                          if self.plot is not None and self.plot.trial is self.data else None)
        if mode == 'raw':
            self.data.raw_emg()
        if self.plot:
            self.plot.disconnect()
        self.plot = SynchronizedPlot(self.figure, self.data, self.motion, channels=self.channels,
                                     mode='heat' if mode == 'heat' else 'wave',
                                     raw=mode == 'raw', bandpass=mode == 'bandpass', motion_signal=signal,
                                     unified=self.unified.get(),
                                     coordinates=coordinates, overlay2000=self.overlay2000.get())
        if previous_range is not None and self.dataset not in GAIT_DATASETS:
            self.plot.set_range(*previous_range)
        self.seek(self.index, reset_range=previous_range is None)
        self.plot.attach(self.canvas)
        self.toolbar.update()

    def position_scene_controls(self, event=None):
        if self.plot is not None:
            if self.dataset in GAIT_DATASETS:
                self.reset_button.place_forget()
                return
            box = self.plot.scene.get_position()
            self.reset_button.place(in_=self.canvas.get_tk_widget(), relx=box.x0,
                                    rely=min(.92, 1-box.y1+.09), anchor='nw')

    def seek(self, index, reset_range=False):
        self.index = int(np.clip(index, 0, len(self.data.time)-1))
        t = float(self.data.time[self.index])
        if self.dataset in GAIT_DATASETS and self.window.get() != '全程':
            width = float(self.window.get().split()[0])
            self.plot.scroll_to(t, width)
        elif self.window.get() != '全程':
            width = float(self.window.get().split()[0])
            left, right = window_limits(self.data.time, t, width)
            current_left, current_right = self.plot.axes[0].get_xlim()
            needs_range = (reset_range or not np.isclose(current_right-current_left, right-left)
                           or t < current_left or t > current_right
                           or (self.playing and t > current_right-.15*width))
            if needs_range and not np.allclose([left, right], [current_left, current_right]):
                self.plot.set_range(left, right)
        elif reset_range:
            self.plot.set_range(float(self.data.time[0]), float(self.data.time[-1]))
        self.plot.update(self.index)
        self.slider_busy = True
        self.slider.set(t)
        self.slider_busy = False
        self.clock.set(f'{t:.3f} / {self.data.time[-1]:.3f} s')

    def seek_time(self, value):
        t = self.data.time
        pos = int(np.clip(np.searchsorted(t, value), 0, len(t)-1))
        if pos > 0 and abs(t[pos-1]-value) < abs(t[pos]-value):
            pos -= 1
        self.seek(pos)

    def seek_slider(self, value):
        if self.slider_busy or self.plot is None:
            return
        self.pause()
        self.seek_time(float(value))

    def click_time(self, event):
        if event.inaxes in self.plot.axes and event.xdata is not None and not self.toolbar.mode:
            self.pause()
            self.seek_time(event.xdata)

    def step_frame(self, delta):
        self.pause()
        self.seek(self.index+delta)

    def reset_range(self, event=None):
        self.seek(self.index, reset_range=True)

    def reset_view(self):
        self.plot.reset_camera()
        self.canvas.draw_idle()
        self.reset_range()

    def reset_clock(self, event=None):
        self.start_clock = time.perf_counter()
        self.start_time = float(self.data.time[self.index])

    def toggle(self):
        if self.playing:
            self.pause()
        else:
            if self.index == len(self.data.time)-1:
                self.seek(0)
            self.playing = True
            self.play_button.configure(text='暂停')
            self.reset_clock()
            self.tick()

    def tick(self):
        self.job = None
        if not self.playing:
            return
        started = time.perf_counter()
        t = self.start_time + (started-self.start_clock)*float(self.speed.get())
        self.seek_time(t)
        if t >= self.data.time[-1]:
            self.pause()
        else:
            delay = 33
            if self.dataset in GAIT_DATASETS:
                delay = max(1, round(1000*(1/30 - (time.perf_counter()-started))))
            self.job = self.root.after(delay, self.tick)

    def pause(self):
        self.playing = False
        if self.job is not None:
            self.root.after_cancel(self.job)
            self.job = None
        if hasattr(self, 'play_button'):
            self.play_button.configure(text='播放')

    def key_play(self, event):
        if event.widget.winfo_class() not in ('TCombobox', 'Entry', 'TEntry', 'TButton'):
            self.toggle()
            return 'break'

    def key_step(self, event, delta):
        if event.widget.winfo_class() not in ('TCombobox', 'Entry', 'TEntry'):
            self.step_frame(delta)
            return 'break'

    def export(self):
        self.pause()
        def save():
            directory = export_snapshot(self.plot, self.output)
            self.status.set(f'已导出：{directory}')
        self.guarded(save)

    def close(self):
        self.pause()
        if self.plot:
            self.plot.disconnect()
        self.root.destroy()


def choose_walking_trial(paths, subject, speed, trial):
    from .k2muse import SPEEDS
    if trial:
        exact = next((p for p in paths if p.name == trial), None)
        if exact:
            subject = subject or exact.parts[-3]
            speed = speed or exact.parent.name
    subject, speed = subject or 'P01', speed or 'Normal'
    try:
        speed = next(name for name, value in SPEEDS.items()
                     if name.lower() == speed.lower() or speed in (str(value), f'{value:g}'))
    except StopIteration:
        raise ValueError('K2MUSE 步速可选 Slow、Normal、Fast 或 0.5、1.0、1.5') from None
    trial = trial or 'Trial01'
    if trial.isdigit():
        trial = f'Trial{int(trial):02d}'
    for path in paths:
        if path.parts[-3:-1] == (subject, speed) and trial in (path.name, trial_key(path, 'k2muse')[2]):
            return path
    raise ValueError(f'没有完整 K2MUSE 试验：{subject} / {speed} / {trial}')


def select_trial(paths, args, library):
    dataset = args.dataset
    if dataset == 'bham':
        from .bham import select_bham
        if args.trial:
            raise ValueError('BHaM_2026 按速度合并试次，请用 --speed 选择记录')
        return select_bham(paths, args.subject, args.speed or args.condition)
    if dataset == 'k2muse':
        return choose_walking_trial(paths, args.subject, args.speed or args.condition, args.trial)
    if dataset == 'baetens':
        from .baetens import SPEEDS
        if not paths:
            raise ValueError(f'{library} 没有完整的 Baetens-2026 文件对，请检查 trial_manifest.csv')
        subject = args.subject or paths[0].parts[-3]
        if subject.isdigit():
            subject = f'Subject{int(subject)}'
        speed = (args.speed or args.condition or 'Normal').capitalize()
        if speed not in SPEEDS:
            raise ValueError('Baetens-2026 步速可选 Slow、Normal、Fast')
        rep = (args.trial or '').lower().removeprefix('rep')
        if args.trial and not rep.isdigit():
            raise ValueError('Baetens-2026 试次请用数字或 Rep 编号')
        # Some groups start at Rep2. An explicitly requested Rep1 must still exist.
        for path in paths:
            if path.parts[-3:-1] == (subject, speed) and (not rep or path.name == f'Rep{int(rep)}'):
                return path
        raise ValueError(f'没有完整 Baetens-2026 试验：{subject} / {speed} / {args.trial or "任意试次"}')
    subject = args.subject or {'quesada': 'S01', 'ultra': 'P01', 'elbow': 'S1'}[dataset]
    condition = args.exercise or args.condition or {'quesada': 'SJ', 'ultra': 'Arm Swing', 'elbow': '0.0kg'}[dataset]
    if dataset != 'ultra' and condition not in (('0.0kg',) if dataset == 'elbow' else ('SJ', 'MJ')):
        raise ValueError(f'{DATASETS[dataset]} 的条件无效：{condition}')
    choices = [p for p in paths if trial_key(p, dataset)[:2] == (subject, condition)]
    if dataset == 'ultra':
        preferred = f'{subject}_{condition.replace(" ", "")}_Normal'
        trial_name = args.trial or next((p.name for p in choices if p.name == preferred),
                                        choices[0].name if choices else preferred)
    elif dataset == 'elbow':
        trial_name = args.trial or (choices[0].parent.name if choices else 'v3')
    else:
        trial_name = args.trial or 'T0'
    for path in choices:
        if trial_key(path, dataset)[2] == trial_name:
            return path
    raise ValueError(f'没有完整配对试验：{subject} / {condition} / {trial_name}（{library}）')


def main(argv=None, default_dataset='quesada'):
    parser = argparse.ArgumentParser(description=' / '.join(DATASETS.values()) + ' 运动与 EMG 查看器')
    parser.add_argument('--dataset', choices=DATASETS, default=default_dataset)
    parser.add_argument('--data', type=Path, help='数据集根目录；默认使用项目 datasets 下的对应目录')
    parser.add_argument('--processed-root', type=Path, help='ULTra 外部包络根目录；默认读取原 EMG 旁的 _envelope.csv')
    parser.add_argument('--subject', help='默认 S01（Quesada）、P01（ULTra 或 K2MUSE）、S1（Elbow）或 Subject1（Baetens）')
    parser.add_argument('--condition', help='Quesada SJ/MJ、ULTra 动作、步行数据集步速或 Elbow-EMG-IMU 0.0kg')
    parser.add_argument('--speed', help='BHaM 可选 60、120 或 Metronome；步行可选 Slow / Normal / Fast，K2MUSE 另支持 0.5 / 1.0 / 1.5 m/s')
    parser.add_argument('--exercise', help='ULTra 动作目录，如 "Arm Swing"')
    parser.add_argument('--trial', help='试验名或派生版本，K2MUSE 支持数字、Trial01 或完整 trial_id，Baetens 支持数字或 Rep1 等')
    parser.add_argument('--motion', choices=['auto', 'schematic', 'opensim', 'markers'], default='auto',
                        help='步行数据集与 Elbow-EMG-IMU 用角度驱动示意，ULTra auto 使用实测标记')
    parser.add_argument('--emg', choices=EMG_MODES.values(),
                        help='步行数据集仅原始肌电，Elbow-EMG-IMU 支持独立带通波形')
    parser.add_argument('--motion-signal', choices=['angle', 'velocity', 'both', 'torque', 'angle7', 'velocity7', 'torque7'],
                        help='步行数据集与 BHaM 默认 both 同时显示角度和角速度，其他数据集默认 angle')
    parser.add_argument('--window', choices=GAIT_WINDOWS, help='步行数据集与 BHaM 支持全程 full 或 5、10 秒时间窗')
    parser.add_argument('--velocity-method', choices=['sg21', 'gradient', 'source'],
                        help='K2MUSE 默认 sg21，可选 gradient。Baetens 默认 source（原始 DX），可选 sg21')
    parser.add_argument('--overlay2000', action='store_true',
                        help='在100 Hz处理后肌电轴上叠加同通道emgFilt2000.csv（仅processed模式）')
    parser.add_argument('--channels', nargs='+', help='通道名，含空格须加引号。K2MUSE 默认 CH5–9，Baetens 默认 CH4–8')
    parser.add_argument('--time', type=float, default=None, help='初始时刻（秒），K2MUSE 默认步态周期起点')
    parser.add_argument('--output', type=Path, help='截图根目录；默认 outputs/<数据集>/visualization')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--check', action='store_true', help='检查所选试验，不打开窗口或生成结果')
    action.add_argument('--preview', action='store_true', help='不打开窗口，导出所选时刻的同步总览和清单')
    args = parser.parse_args(argv)
    try:
        ultra = args.dataset == 'ultra'
        elbow = args.dataset == 'elbow'
        walking = args.dataset in GAIT_DATASETS
        bham = args.dataset == 'bham'
        dataset_name = DATASETS[args.dataset]
        library = (args.data or PROJECT / 'datasets' / dataset_name).resolve()
        output = (args.output or PROJECT / 'outputs' / dataset_name / 'visualization').resolve()
        if not ultra and (args.exercise or args.processed_root):
            raise ValueError('--exercise 和 --processed-root 仅用于 ULTra')
        if args.speed and (args.dataset not in DUAL_SIGNALS or args.condition):
            raise ValueError('--speed 仅用于步行数据集和 BHaM，且与 --condition 二选一')
        if args.dataset not in DUAL_SIGNALS and (args.window or args.motion_signal == 'both'):
            raise ValueError('--window 与 --motion-signal both 仅支持步行数据集和 BHaM')
        if args.velocity_method and not walking:
            raise ValueError('--velocity-method 仅支持 K2MUSE 和 Baetens-2026')
        window = args.window or ('5' if walking else 'full')
        paths = discover(library, args.dataset)
        path = select_trial(paths, args, library)
        data = load_trial(path, args.dataset, args.processed_root)
        if args.velocity_method:
            data.set_velocity_method(args.velocity_method)
        motion = create_motion(data, args.motion)
        mode = args.emg or ('processed' if data.processed_available else 'raw')
        if walking and mode != 'raw':
            raise ValueError(f'{dataset_name} 仅提供原始肌电，请使用 --emg raw')
        if mode == 'bandpass' and data.bandpass is None:
            raise ValueError('当前数据没有独立带通肌电')
        if mode in ('processed', 'heat'):
            data.processed_emg()
        if args.overlay2000:
            if args.dataset != 'quesada':
                raise ValueError(f'{dataset_name} 不提供 --overlay2000')
            if mode != 'processed':
                raise ValueError('--overlay2000 需要 --emg processed')
            data.emg2000()
        requested = args.motion_signal or ('both' if args.dataset in DUAL_SIGNALS else 'angle')
        all_seven = requested.endswith('7')
        signal = requested.removesuffix('7')
        if signal not in data.available_signals:
            raise ValueError(f'{data.dataset} 不提供 {signal} 数据；不能生成或显示虚构力矩')
        if all_seven and len(data.coordinates) != 7:
            raise ValueError('七自由度显示需要七个可用运动坐标')
        if walking and args.channels:
            aliases = {f'CH{i+1}': name for i, name in enumerate(data.channels)}
            if args.dataset == 'baetens':
                aliases.update({name.upper(): channel for name, channel in zip(data.channel_names, data.channels)})
            args.channels = [aliases.get(c.upper(), c) for c in args.channels]
        if args.channels and any(c not in data.channels for c in args.channels):
            raise ValueError(f'通道名不匹配，当前可选：{data.channels}')
        channels = list(dict.fromkeys(data.channels.index(c) for c in args.channels)) if args.channels else default_channels(data)
        selected_time = data.time[getattr(motion, 'default_index', 0)] if args.time is None else args.time
        if not np.isfinite(selected_time) or not data.time[0] <= selected_time <= data.time[-1]:
            raise ValueError(f'--time 必须位于 [{data.time[0]}, {data.time[-1]}] 秒')
        index = int(np.argmin(np.abs(data.time-selected_time)))
        if mode == 'raw':
            data.raw_emg()
        if args.check:
            frames = np.arange(len(data.time))
            if elbow:
                frames = frames[np.isfinite(data.angles[:, data.coordinates.index('elbow_flexion')])]
            for i in frames[np.linspace(0, len(frames)-1, 20, dtype=int)]:
                if walking:
                    visible = np.isfinite(motion.pose(int(i))).all(axis=(1, 2))
                    if not np.array_equal(motion.valid[i], visible):
                        raise ValueError('下肢动画与角度有效范围不一致')
                elif bham and not motion.connected:
                    if np.isfinite(motion.pose(int(i))).any():
                        raise ValueError('测力臂未连接，应隐藏手臂')
                elif not ultra and not np.isfinite(motion.pose(int(i))).all():
                    raise ValueError('运动姿态存在非有限值')
            unpaired = []
            if ultra:
                from .ultra import unpaired_emg
                unpaired = [p.relative_to(library).as_posix() for p in unpaired_emg(library)]
            summary = {'dataset': data.dataset, 'trial': data.title, 'samples': len(data.time),
                              'time_range': [float(data.time[0]), float(data.time[-1])],
                              'channels': data.channels, 'coordinates': data.coordinates,
                              'available_signals': data.available_signals, 'emg_mode': mode,
                              'paired_trials': len(paths), 'unpaired_emg': unpaired,
                       'motion': motion.label, 'assumptions': motion.note,
                       'notes': data.notes}
            if bham:
                summary.update(speed=data.metadata['speed'], trials=data.metadata['trial_ids'].tolist(),
                               gaps=len(data.metadata['gap_indices']), emg_hz=3000,
                               emg_unit=data.raw_unit if mode == 'raw' else data.emg_unit,
                               joint_smoothing=data.smoothed, preprocessing=data.metadata.get('preprocessing'),
                               p95_uV=data.metadata.get('p95_uV'),
                               selected_channels=[data.channels[c] for c in channels], motion_signal=signal,
                               velocity_source='Velocity', window=window)
            if elbow:
                summary['cycles'] = len(data.cycle_spans)
                summary['alignment'] = data.metadata['alignment']
            if walking:
                summary.update(trial_id=data.metadata['trial_id'],
                               velocity_method=data.velocity_method, velocity_source=data.velocity_source,
                               emg_unit=data.raw_unit, muscle_names=data.channel_names,
                               selected_channels=[data.channels[c] for c in channels],
                               selected_coordinates=data.default_coordinates, motion_signal=signal, window=window,
                               current_time_s=float(data.time[index]))
                if motion.has_events:
                    summary.update(speed_m_s=float(data.metadata['speed_m_s']), event_cutoff_s=motion.cutoff,
                                   cycles={side: len(cycles) for side, cycles in motion.cycles.items()})
                else:
                    summary.update(speed=data.metadata['speed'], status=data.metadata['status'],
                                   emg_hz=int(data.metadata['emg_hz']), gon_hz=int(data.metadata['gon_hz']))
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return
        configure_fonts()
        if args.preview:
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            figure = Figure(figsize=(16, 10), dpi=100)
            plot = SynchronizedPlot(figure, data, motion, channels=channels,
                                    raw=mode == 'raw', bandpass=mode == 'bandpass',
                                    mode='heat' if mode == 'heat' else 'wave',
                                    motion_signal=signal, coordinates=list(data.coordinates) if all_seven else None,
                                    overlay2000=args.overlay2000)
            canvas = FigureCanvasAgg(figure)
            if walking and window != 'full':
                plot.scroll_to(data.time[index], float(window))
            if bham and window != 'full':
                plot.set_range(*window_limits(data.time, data.time[index], float(window)))
            plot.attach(canvas)
            plot.update(index)
            print(export_snapshot(plot, output))
        else:
            import tkinter as tk
            root = tk.Tk()
            viewer = Viewer(root, library, path, backend=args.motion,
                            channels=channels, mode=mode, output=output,
                            dataset=args.dataset, processed_root=args.processed_root,
                            velocity_method=args.velocity_method)
            if args.overlay2000:
                viewer.overlay2000.set(True)
                viewer.toggle_emg2000()
            if walking:
                viewer.window.set(GAIT_WINDOWS[window])
            if bham and window != 'full':
                viewer.window.set(f'{window} 秒')
            if MOTION_VIEWS[viewer.motion_signal.get()] != (signal, all_seven):
                viewer.motion_signal.set(next(name for name, value in MOTION_VIEWS.items() if value == (signal, all_seven)))
                viewer.rebuild()
            viewer.seek(index, reset_range=walking and window == 'full')
            root.mainloop()
    except (OSError, ValueError, ImportError, KeyError, RuntimeError) as error:
        parser.exit(1, f'错误：{error}\n')


if __name__ == '__main__':
    main()
