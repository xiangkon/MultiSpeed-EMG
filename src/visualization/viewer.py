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
from .motion import create_motion
from .plotting import SynchronizedPlot, configure_fonts


DATASETS = {'quesada': 'Quesada', 'ultra': 'ULTra-MoCap', 'elbow': 'Elbow-EMG-IMU'}
EMG_MODES = {'处理后肌电': 'processed', '原始肌电': 'raw', '带通肌电': 'bandpass', '肌电热图': 'heat'}
MOTION_VIEWS = {'角度': ('angle', False), '角速度': ('velocity', False), '力矩': ('torque', False),
                '七自由度角度': ('angle', True), '七自由度角速度': ('velocity', True),
                '七自由度力矩': ('torque', True)}


def motion_views(trial):
    return [label for label, (signal, all_seven) in MOTION_VIEWS.items()
            if signal in trial.available_signals and (not all_seven or len(trial.coordinates) == 7)]


def trial_key(path, dataset):
    return (path.name, '0.0kg', path.parent.name) if dataset == 'elbow' else path.parts[-3:]


def export_snapshot(plot, root=None):
    """Create a new immutable-by-default snapshot directory and its metadata."""
    import matplotlib
    now = datetime.now(ZoneInfo('Asia/Shanghai'))
    trial = plot.trial
    if root is None:
        root = PROJECT / 'outputs' / trial.dataset / 'visualization'
    name = trial.title.replace(' / ', '_') + '_' + now.strftime('%Y%m%d_%H%M%S')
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
                 mode='processed', output=None, dataset='quesada', processed_root=None):
        import tkinter as tk
        from tkinter import ttk
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

        self.root, self.library, self.backend = root, Path(library).resolve(), backend
        self.dataset, self.processed_root = dataset, processed_root
        self.output = Path(output if output is not None else
                           PROJECT / 'outputs' / DATASETS[dataset] / 'visualization').resolve()
        self.paths = discover(self.library, dataset)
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
        ttk.Button(header, text='选择数据目录', command=self.open_library).pack(side='left', padx=(0, 10))
        self.subject, self.condition, self.trial_name = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.boxes = []
        for title, variable, width in [('受试者', self.subject, 8),
                                       ('动作' if dataset == 'ultra' else '条件', self.condition, 17 if dataset == 'ultra' else 6),
                                       ('试验', self.trial_name, 29 if dataset == 'ultra' else 8)]:
            ttk.Label(header, text=title).pack(side='left', padx=(8, 4))
            box = ttk.Combobox(header, textvariable=variable, width=width, state='readonly')
            box.pack(side='left')
            box.bind('<<ComboboxSelected>>', self.choose)
            self.boxes.append(box)
        self.overlay2000 = tk.BooleanVar(value=False)
        self.overlay_button = ttk.Checkbutton(header, text='叠加 2000 Hz 肌电', variable=self.overlay2000,
                                              command=self.toggle_emg2000)
        self.overlay_button.pack(side='left', padx=(12, 4))
        ttk.Button(header, text='上一条', command=lambda: self.step_trial(-1)).pack(side='left', padx=(4, 4))
        ttk.Button(header, text='下一条', command=lambda: self.step_trial(1)).pack(side='left')
        self.play_button = ttk.Button(header, text='播放', command=self.toggle)
        self.play_button.pack(side='left', padx=(8, 4))
        ttk.Button(header, text='导出同步截图', command=self.export).pack(side='right')
        controls = ttk.Frame(root, padding=(10, 4))
        controls.grid(row=1, column=0, sticky='ew')
        mode_label = next(label for label, value in EMG_MODES.items() if value == mode)
        self.mode, self.window, self.speed = tk.StringVar(value=mode_label), tk.StringVar(value='全程'), tk.StringVar(value='1')
        for label, variable, values, callback, width in [
                ('肌电', self.mode, list(EMG_MODES), self.rebuild_safe, 11),
                ('时间窗', self.window, ['全程', '5 秒', '10 秒'], self.reset_range, 8),
                ('倍速', self.speed, ['0.25', '0.5', '1', '2'], self.reset_clock, 5)]:
            ttk.Label(controls, text=label).pack(side='left', padx=(8, 4))
            box = ttk.Combobox(controls, textvariable=variable, values=values, width=width, state='readonly')
            box.pack(side='left')
            box.bind('<<ComboboxSelected>>', callback)
            if label == '肌电':
                self.mode_box = box
        ttk.Button(controls, text='选择肌电通道', command=self.choose_channels).pack(side='left', padx=8)
        ttk.Button(controls, text='选择运动坐标', command=self.choose_coordinates).pack(side='left', padx=4)
        self.motion_signal = tk.StringVar(value='角度')
        ttk.Label(controls, text='运动曲线').pack(side='left', padx=(8, 4))
        self.signal_box = ttk.Combobox(controls, textvariable=self.motion_signal, values=list(MOTION_VIEWS),
                                      state='readonly', width=14)
        self.signal_box.pack(side='left')
        self.signal_box.bind('<<ComboboxSelected>>', self.rebuild_safe)
        self.unified = tk.BooleanVar(value=False)
        ttk.Checkbutton(controls, text='统一肌电纵轴', variable=self.unified,
                        command=self.rebuild_safe).pack(side='left', padx=6)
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
        subject, condition, trial = trial_key(self.data.path, self.dataset)
        self.subject.set(subject)
        self.condition.set(condition)
        self.trial_name.set(trial)
        keys = [trial_key(path, self.dataset) for path in self.paths]
        values = [sorted({key[0] for key in keys}, key=natural_key),
                  sorted({key[1] for key in keys if key[0] == subject}),
                  [key[2] for key in keys if key[:2] == (subject, condition)]]
        for box, choices in zip(self.boxes, values):
            box['values'] = choices

    def load(self, path):
        self.pause()
        candidate = load_trial(path, self.dataset, self.processed_root)
        motion = create_motion(candidate, self.backend)
        support = {'processed': candidate.processed_available, 'heat': candidate.processed_available,
                   'raw': candidate.raw_available, 'bandpass': candidate.bandpass is not None}
        available_modes = [label for label, mode in EMG_MODES.items() if support[mode]]
        mode_label = self.mode.get() if self.mode.get() in available_modes else available_modes[0]
        if EMG_MODES[mode_label] == 'raw':
            candidate.raw_emg()
        self.data, self.motion = candidate, motion
        self.index = getattr(motion, 'default_index', 0)
        if self.channels is None or any(c >= len(candidate.channels) for c in self.channels):
            self.channels = list(range(len(candidate.channels)))
        self.mode_box['values'] = available_modes
        self.mode.set(mode_label)
        has2000 = candidate.dataset == 'Quesada' and (candidate.path / 'emgFilt2000.csv').is_file()
        self.overlay_button.configure(state='normal' if has2000 else 'disabled')
        if not has2000:
            self.overlay2000.set(False)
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
                        'elbow': 'IMU 100 Hz / EMG 2000 Hz'}[self.dataset]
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
            p for p in self.paths if p.parts[-3:-1] == self.data.path.parts[-3:-1]]
        index = paths.index(self.data.path)
        target = int(np.clip(index+delta, 0, len(paths)-1))
        if target != index:
            self.guarded(lambda: self.load(paths[target]))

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
                self.load(paths[0])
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
        for i, (name, variable) in enumerate(zip(self.data.channels, variables)):
            ttk.Checkbutton(dialog, text=f'{name} · {self.data.channel_names[i]}', variable=variable).grid(
                row=i//3, column=i%3, padx=15, pady=8, sticky='w')
        def apply():
            chosen = [i for i, variable in enumerate(variables) if variable.get()]
            if not chosen:
                messagebox.showwarning('通道选择', '至少选择一个通道', parent=dialog)
                return
            self.channels = chosen
            dialog.destroy()
            self.rebuild_safe()
        row = (len(variables)+2)//3
        ttk.Button(dialog, text='全选', command=lambda: [v.set(True) for v in variables]).grid(row=row, column=0, pady=10)
        ttk.Button(dialog, text='仅肱二/三头肌', command=lambda: [v.set('肱二' in self.data.channel_names[i] or '肱三' in self.data.channel_names[i]) for i,v in enumerate(variables)]).grid(row=row, column=1)
        ttk.Button(dialog, text='应用', command=apply).grid(row=row, column=2)

    def choose_coordinates(self):
        import tkinter as tk
        from tkinter import ttk, messagebox
        dialog = tk.Toplevel(self.root)
        dialog.title('选择独立显示的运动坐标')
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
        self.plot.attach(self.canvas)
        self.toolbar.update()
        if previous_range is not None:
            self.plot.set_range(*previous_range)
        self.seek(self.index, reset_range=previous_range is None)

    def position_scene_controls(self, event=None):
        if self.plot is not None:
            box = self.plot.scene.get_position()
            self.reset_button.place(in_=self.canvas.get_tk_widget(), relx=box.x0,
                                    rely=min(.92, 1-box.y1+.09), anchor='nw')

    def seek(self, index, reset_range=False):
        self.index = int(np.clip(index, 0, len(self.data.time)-1))
        t = float(self.data.time[self.index])
        if self.window.get() != '全程':
            width = float(self.window.get().split()[0])
            left = max(float(self.data.time[0]), min(t-width/2, float(self.data.time[-1])-width))
            right = min(left+width, float(self.data.time[-1]))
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
        t = self.start_time + (time.perf_counter()-self.start_clock)*float(self.speed.get())
        self.seek_time(t)
        if t >= self.data.time[-1]:
            self.pause()
        else:
            self.job = self.root.after(33, self.tick)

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


def main(argv=None, default_dataset='quesada'):
    parser = argparse.ArgumentParser(description='Quesada / ULTra-MoCap / Elbow-EMG-IMU 运动与 EMG 查看器')
    parser.add_argument('--dataset', choices=DATASETS, default=default_dataset)
    parser.add_argument('--data', type=Path, help='数据集根目录；默认使用项目 datasets 下的对应目录')
    parser.add_argument('--processed-root', type=Path, help='ULTra 外部包络根目录；默认读取原 EMG 旁的 _envelope.csv')
    parser.add_argument('--subject', help='默认 S01（Quesada）、P01（ULTra）或 S1（Elbow-EMG-IMU）')
    parser.add_argument('--condition', help='Quesada SJ/MJ、ULTra 动作或 Elbow-EMG-IMU 0.0kg')
    parser.add_argument('--exercise', help='ULTra 动作目录，如 "Arm Swing"')
    parser.add_argument('--trial', help='Quesada 试验目录、ULTra 试验名或 Elbow-EMG-IMU 派生版本')
    parser.add_argument('--motion', choices=['auto', 'schematic', 'opensim', 'markers'], default='auto',
                        help='Elbow-EMG-IMU 用候选肘角度驱动示意；ULTra auto 使用实测标记')
    parser.add_argument('--emg', choices=EMG_MODES.values(),
                        help='默认处理后肌电；Elbow-EMG-IMU 支持独立带通波形')
    parser.add_argument('--motion-signal', choices=['angle', 'velocity', 'torque', 'angle7', 'velocity7', 'torque7'], default='angle',
                        help='初始运动量；后缀7显示全部七坐标；ULTra 不提供力矩，角速度由 IK 求导')
    parser.add_argument('--overlay2000', action='store_true',
                        help='在100 Hz处理后肌电轴上叠加同通道emgFilt2000.csv（仅processed模式）')
    parser.add_argument('--channels', nargs='+', help='当前数据集的通道名，默认全部；含空格的名称须加引号')
    parser.add_argument('--time', type=float, default=None, help='预览时刻（秒），默认试验起点')
    parser.add_argument('--output', type=Path, help='截图根目录；默认 outputs/<数据集>/visualization')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--check', action='store_true', help='检查所选试验，不打开窗口或生成结果')
    action.add_argument('--preview', action='store_true', help='不打开窗口，导出所选时刻的同步总览和清单')
    args = parser.parse_args(argv)
    try:
        ultra = args.dataset == 'ultra'
        elbow = args.dataset == 'elbow'
        dataset_name = DATASETS[args.dataset]
        library = (args.data or PROJECT / 'datasets' / dataset_name).resolve()
        output = (args.output or PROJECT / 'outputs' / dataset_name / 'visualization').resolve()
        subject = args.subject or {'quesada': 'S01', 'ultra': 'P01', 'elbow': 'S1'}[args.dataset]
        default_condition = {'quesada': 'SJ', 'ultra': 'Arm Swing', 'elbow': '0.0kg'}[args.dataset]
        condition = args.exercise or args.condition or default_condition
        if not ultra and (args.exercise or args.processed_root):
            raise ValueError('--exercise 和 --processed-root 仅用于 ULTra')
        if not ultra and condition not in (('0.0kg',) if elbow else ('SJ', 'MJ')):
            raise ValueError(f'{dataset_name} 的条件无效：{condition}')
        paths = discover(library, args.dataset)
        choices = [p for p in paths if trial_key(p, args.dataset)[:2] == (subject, condition)]
        if ultra:
            preferred = f'{subject}_{condition.replace(" ", "")}_Normal'
            trial_name = args.trial or next((p.name for p in choices if p.name == preferred),
                                            choices[0].name if choices else preferred)
        elif elbow:
            trial_name = args.trial or (choices[0].parent.name if choices else 'v3')
        else:
            trial_name = args.trial or 'T0'
        path = next((path for path in choices if trial_key(path, args.dataset)[2] == trial_name), None)
        if path is None:
            raise ValueError(f'没有完整配对试验：{subject} / {condition} / {trial_name}（{library}）')
        data = load_trial(path, args.dataset, args.processed_root)
        motion = create_motion(data, args.motion)
        mode = args.emg or ('processed' if data.processed_available else 'raw')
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
        all_seven = args.motion_signal.endswith('7')
        signal = args.motion_signal.removesuffix('7')
        if signal not in data.available_signals:
            raise ValueError(f'{data.dataset} 不提供 {signal} 数据；不能生成或显示虚构力矩')
        if all_seven and len(data.coordinates) != 7:
            raise ValueError('七自由度显示需要七个可用运动坐标')
        if args.channels and any(c not in data.channels for c in args.channels):
            raise ValueError(f'通道名不匹配，当前可选：{data.channels}')
        channels = list(dict.fromkeys(data.channels.index(c) for c in args.channels)) if args.channels else list(range(len(data.channels)))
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
                if not ultra and not np.isfinite(motion.pose(int(i))).all():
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
            if elbow:
                summary['cycles'] = len(data.cycle_spans)
                summary['alignment'] = data.metadata['alignment']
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
            plot.attach(canvas)
            plot.update(index)
            print(export_snapshot(plot, output))
        else:
            import tkinter as tk
            root = tk.Tk()
            viewer = Viewer(root, library, path, backend=args.motion,
                            channels=channels, mode=mode, output=output,
                            dataset=args.dataset, processed_root=args.processed_root)
            if args.overlay2000:
                viewer.overlay2000.set(True)
                viewer.toggle_emg2000()
            if args.motion_signal != 'angle':
                viewer.motion_signal.set(next(name for name, value in MOTION_VIEWS.items() if value == (signal, all_seven)))
                viewer.rebuild()
            viewer.seek(index)
            root.mainloop()
    except (OSError, ValueError, ImportError, KeyError, RuntimeError) as error:
        parser.exit(1, f'错误：{error}\n')


if __name__ == '__main__':
    main()
