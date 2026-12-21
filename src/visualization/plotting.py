"""Shared desktop/PNG layout and fast synchronized cursor updates."""
from contextlib import contextmanager

import matplotlib
from matplotlib import font_manager
import numpy as np

from .motion import body_reference


COLORS = dict(zip(('elv_angle', 'shoulder_elv', 'shoulder_rot', 'elbow_flexion',
                   'pro_sup', 'deviation', 'flexion'),
                  ('#8872aa', '#3278a5', '#4d9982', '#c56a39', '#b49242', '#ae7199', '#618a75')))
EMG_COLORS = ['#367ba3', '#5593b2', '#86afbf', '#a86a9b', '#478c79', '#a96d42',
              '#be8e55', '#d2af72', '#6c72a9', '#9790bc', '#5a9793', '#899854']


def configure_fonts():
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in ('Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei'):
        if name in available:
            matplotlib.rcParams['font.sans-serif'] = [name, 'DejaVu Sans']
            break
    matplotlib.rcParams.update({'axes.unicode_minus': False, 'font.size': 9,
                               'axes.spines.top': False, 'axes.spines.right': False})


def display_envelope(t, values, left, right, bins=1400):
    """Min/max per display bin retains narrow raw-EMG peaks (no resampling)."""
    mask = (t >= left) & (t <= right)
    t, values = t[mask], values[mask]
    if len(t) <= 2 * bins:
        return t, values
    edges = np.linspace(0, len(t), bins + 1, dtype=int)
    indices = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        section = values[lo:hi]
        indices.extend(sorted((lo + int(np.argmin(section)), lo + int(np.argmax(section)))))
    return t[indices], values[indices]


class SynchronizedPlot:
    def __init__(self, figure, trial, motion, channels=None, mode='wave',
                 motion_signal='angle', unified=False, raw=False, coordinates=None, overlay2000=False,
                 bandpass=False):
        self.figure, self.trial, self.motion = figure, trial, motion
        self.channels = list(range(len(trial.channels))) if channels is None else list(channels)
        emg_mode = 'heat' if mode == 'heat' else 'raw' if raw else 'bandpass' if bandpass else 'processed'
        self.settings = {'mode': emg_mode,
                         'motion_signal': motion_signal, 'unified_emg_scale': unified,
                         'overlay2000': overlay2000}
        if overlay2000 and trial.dataset != 'Quesada':
            raise ValueError(f'{trial.dataset} 不能使用 100/2000 Hz 叠加')
        if overlay2000 and emg_mode != 'processed':
            raise ValueError('2000 Hz 对照需要处理后肌电波形模式')
        if bandpass and trial.bandpass is None:
            raise ValueError('当前数据没有独立带通肌电')
        derived = trial.emg2000() if overlay2000 else None
        if motion_signal not in trial.available_signals:
            raise ValueError(f'当前数据不提供运动曲线：{motion_signal}')
        if not self.channels or any(c < 0 or c >= len(trial.channels) for c in self.channels):
            raise ValueError('至少选择一个肌电通道')
        self.selected_coordinates = (trial.default_coordinates
                                     if coordinates is None else list(coordinates))
        if not self.selected_coordinates or any(n not in trial.coordinates for n in self.selected_coordinates):
            raise ValueError('至少选择一个有效的运动坐标')
        self.settings['coordinates'] = self.selected_coordinates
        self.settings['body_reference'] = {
            'ULTra-MoCap': '首帧有效实测标记连线',
            'Quesada': '静止人体比例示意，按首帧肩位置定位；非测量的躯干与下肢',
            'Elbow-EMG-IMU': '固定人体示意比例，候选肘角度驱动屈伸',
        }.get(trial.dataset)
        raw_unit = 'V' if trial.dataset == 'ULTra-MoCap' else trial.raw_unit
        self.settings['emg_unit'] = raw_unit if raw else trial.emg_unit
        self.settings['velocity_source'] = {
            'ULTra-MoCap': 'IK 数值求导', 'Elbow-EMG-IMU': 'IMU 候选角度数值求导',
        }.get(trial.dataset, '原始速度文件')
        imu_preview = trial.dataset == 'Elbow-EMG-IMU'
        if imu_preview:
            self.settings['alignment'] = trial.metadata['alignment']
            if trial.metadata.get('angle_lowpass'):
                self.settings['angle_lowpass'] = trial.metadata['angle_lowpass']
        self.axes, self.cursors, self.dynamic, self.raw_lines = [], [], [], []
        self.index, self.background, self.canvas = 0, None, None
        figure.clear()
        figure.set_facecolor('#fbfcfd')
        channel_labels = ([f'CH{i + 1}' for i in range(len(trial.channels))]
                          if imu_preview else trial.channels)
        left_margin = .055
        grid = figure.add_gridspec(2, 2, width_ratios=[1, 2.05],
                                  height_ratios=[max(1.8, .85*len(self.selected_coordinates)), 6],
                                  left=left_margin, right=.92, top=.93, bottom=.075,
                                  hspace=.25 if imu_preview else .34, wspace=.22)
        self.scene = figure.add_subplot(grid[:, 0], projection='3d')
        self.build_scene()
        motion_grid = grid[0, -1].subgridspec(len(self.selected_coordinates), 1, hspace=.22)
        anchor = None
        for row, name in enumerate(self.selected_coordinates):
            j = trial.coordinates.index(name)
            color = COLORS.get(name, '#478c79')
            ax = figure.add_subplot(motion_grid[row, 0], sharex=anchor)
            if anchor is None:
                anchor = ax
            self.axes.append(ax)
            values = {'angle': lambda: np.rad2deg(trial.angles[:, j]),
                      'velocity': lambda: np.rad2deg(trial.velocity[:, j]),
                      'torque': lambda: trial.torque[:, j]}[motion_signal]()
            ax.plot(trial.time, values, color=color, lw=1.2)
            unit = {'angle': '°', 'velocity': '°/s', 'torque': 'N·m'}[motion_signal]
            ax.set_ylabel(f'{trial.coordinate_names.get(name, name)}\n{unit}', fontsize=7,
                          rotation=0, ha='right', va='center')
            # In-axis names keep seven independent rows readable without title overlap.
            annotation = name + (' · IK 数值求导' if trial.dataset == 'ULTra-MoCap' and motion_signal == 'velocity' else '')
            ax.text(.005, .85, annotation, transform=ax.transAxes, fontsize=6.5, va='top', color=color,
                    bbox={'facecolor': 'white', 'alpha': .7, 'edgecolor': 'none', 'pad': .5})
            ax.tick_params(axis='y', labelsize=7)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2))
        if trial.cycle_spans:
            colors = {'slow': '#d7e9f5', 'normal': '#d5eadd', 'fast': '#f6dfce'}
            labels = {'slow': '慢速', 'normal': '常速', 'fast': '高速'}
            seen = set()
            for left, right, speed in trial.cycle_spans:
                anchor.axvspan(left, right, color=colors[speed], alpha=.8, lw=0,
                               label=labels[speed] if speed not in seen else None)
                seen.add(speed)
            anchor.legend(loc='upper right', ncols=3, frameon=False, fontsize=7)
        bottom = grid[-1, -1]
        if mode == 'heat':
            trial.processed_emg()
            ax = figure.add_subplot(bottom, sharex=anchor)
            self.axes.append(ax)
            values = trial.emg[:, self.channels].T
            dt = float(np.median(np.diff(trial.time)))
            image = ax.imshow(values, aspect='auto', origin='upper', interpolation='nearest',
                              extent=[trial.time[0] - dt/2, trial.time[-1] + dt/2,
                                      len(self.channels)-.5, -.5], cmap='viridis',
                              vmin=float(values.min()), vmax=float(values.max()))
            ax.set_yticks(range(len(self.channels)),
                          [f'{channel_labels[c]} {trial.channel_names[c]}' for c in self.channels], fontsize=7)
            label = '肌电包络热图' if imu_preview else '处理后肌电'
            ax.set_title(f'{label} · {trial.emg_unit}', fontsize=9, loc='left')
            # A dedicated outer inset avoids shrinking the shared time-axis width.
            color_ax = ax.inset_axes([1.025, .12, .018, .76])
            figure.colorbar(image, cax=color_ax, label=trial.emg_unit)
        else:
            sub = bottom.subgridspec(len(self.channels), 1, hspace=.14)
            source_t, source_values = (trial.raw_emg() if raw else trial.bandpass
                                       if bandpass else trial.processed_emg())
            common = source_values[:, self.channels]
            limits = float(common.min()), float(common.max())
            if derived is not None:
                derived_t, derived_values = derived
                visible = derived_values[(derived_t >= trial.time[0]) & (derived_t <= trial.time[-1])][:, self.channels]
                limits = min(limits[0], float(visible.min())), max(limits[1], float(visible.max()))
            for row, channel in enumerate(self.channels):
                ax = figure.add_subplot(sub[row], sharex=anchor)
                self.axes.append(ax)
                t, y = display_envelope(source_t, source_values[:, channel], trial.time[0], trial.time[-1])
                line, = ax.plot(t, y, color='#3278a5' if overlay2000 else EMG_COLORS[channel],
                                lw=1 if overlay2000 else .65, label='100 Hz（原发布）' if overlay2000 else '肌电')
                if derived is not None:
                    display_t, display_y = display_envelope(derived_t, derived_values[:,channel],
                                                           trial.time[0], trial.time[-1])
                    derived_line, = ax.plot(display_t, display_y, color='#d0783b', lw=.9,
                                            ls='--', alpha=.9, label='2000 Hz（新预处理）')
                    self.raw_lines.append((derived_line, derived_t, derived_values[:,channel]))
                if raw or trial.processed is not None:
                    self.raw_lines.append((line, source_t, source_values[:, channel]))
                ax.set_ylabel(f'{channel_labels[channel]}\n{trial.channel_names[channel]}',
                              rotation=0, ha='right', va='center', fontsize=7)
                ax.tick_params(axis='y', labelsize=6, pad=1)
                ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2))
                if unified:
                    pad = max((limits[1]-limits[0])*.08, 1e-6)
                    ax.set_ylim(limits[0]-pad, limits[1]+pad)
                if row == 0:
                    label = {'raw': '原始肌电', 'bandpass': '20–450 Hz 带通肌电',
                             'processed': '肌电包络' if imu_preview else '处理后肌电'}[emg_mode]
                    title = ('100 / 2000 Hz 处理后肌电对照 · MVC 归一化值' if overlay2000
                             else f'{label} · {self.settings["emg_unit"]}')
                    ax.set_title(title,
                                 loc='left', fontsize=9, pad=8)
                    if overlay2000:
                        ax.legend(loc='upper right', ncols=2, fontsize=6.5, frameon=False)
        for ax in self.axes:
            ax.set_facecolor('white')
            ax.grid(alpha=.15, lw=.6)
            ax.tick_params(axis='x', labelbottom=False, labelsize=8)
            cursor = ax.axvline(trial.time[0], color='#dc5260', lw=1, animated=True)
            self.cursors.append(cursor)
        self.axes[-1].tick_params(axis='x', labelbottom=True)
        self.axes[-1].set_xlabel(trial.time_label)
        self.axes[0].set_xlim(trial.time[0], trial.time[-1])
        self.dynamic.extend(self.cursors)
        heading = '运动与 EMG 候选对齐' if imu_preview else '运动与 EMG 同步查看'
        figure.suptitle(f'{trial.dataset} · {trial.title}  |  {heading}',
                       x=left_margin, ha='left', fontsize=14, color='#263c4b')
        self.footer = figure.text(left_margin, .025, '', fontsize=8, color='#607581', animated=True)
        self.dynamic.append(self.footer)

    def build_scene(self):
        ax = self.scene
        indices = np.linspace(0, len(self.trial.time)-1, min(80, len(self.trial.time)), dtype=int)
        points = np.concatenate([self.motion.pose(int(i)) for i in indices])
        if hasattr(self.motion, 'reference'):
            self.body_chains, torso = self.motion.reference()
        else:
            metadata = self.trial.metadata
            lengths = [metadata['measures'][name] for name in ('arm', 'forearm', 'hand')]
            self.body_chains, torso = body_reference(self.motion.pose(0)[0], metadata['height'], lengths)
        for name, chain in self.body_chains.items():
            ax.plot(*chain.T, color='#bac5cd', lw=3 if 'leg' in name or name == 'other_arm' else 1.8,
                    solid_capstyle='round', alpha=.85)
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        if len(torso):
            ax.add_collection3d(Poly3DCollection([torso], facecolors='#dce4e9',
                                                edgecolors='#adbcc7', linewidths=1, alpha=.3))
        points = np.vstack([getattr(self.motion, 'scene_points', points), *self.body_chains.values(), torso])
        points = points[np.isfinite(points).all(axis=1)]
        center = (points.min(axis=0)+points.max(axis=0))/2
        spans = np.maximum(np.ptp(points, axis=0)*1.18, [.7,.65,.5])
        self.limits = [(float(c-span/2), float(c+span/2)) for c,span in zip(center, spans)]
        self.reset_camera()
        ax.set_box_aspect(spans, zoom=1.12)
        ax.set_xlabel('X (m)', fontsize=8)
        ax.set_ylabel('Y (m)', fontsize=8)
        ax.set_zlabel('Z ↑ (m)', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title('人体参照与上肢运动', fontsize=11, pad=35)
        self.arm_lines = [ax.plot([], [], [], color=color, lw=width, marker='o',
                                  markersize=6, solid_capstyle='round', animated=True)[0]
                          for color, width in [('#728b9a', 8), ('#3278a5', 7), ('#c89e75', 5)]]
        self.dynamic.extend(self.arm_lines)
        self.scene_info = self.figure.text(.06, .18, '', fontsize=9,
                                           color='#314957', va='top', animated=True)
        self.dynamic.append(self.scene_info)
        # Fixed explanatory note is deliberately visible in exported images.
        note = self.motion.label + ('\n灰色：首帧实测标记参照；彩色：右上肢标记'
                                    if self.trial.dataset == 'ULTra-MoCap'
                                    else '\n灰色：静止人体比例示意；彩色：运动侧上肢')
        ax.text2D(.0, 1.025, note, transform=ax.transAxes, fontsize=7, color='#8b674c', va='bottom')
        self.figure.text(.06, .12, self.motion.note.replace('；', '；\n').replace('。', '。\n').strip(),
                         fontsize=7, color='#8b674c', va='top')

    def reset_camera(self):
        self.scene.view_init(elev=10, azim=-60)
        for setter, limits in zip((self.scene.set_xlim, self.scene.set_ylim, self.scene.set_zlim), self.limits):
            setter(*limits)

    def attach(self, canvas):
        self.canvas = canvas
        self.event_id = canvas.mpl_connect('draw_event', self.after_draw)
        canvas.draw()

    def after_draw(self, event):
        self.background = self.canvas.copy_from_bbox(self.figure.bbox)
        self.paint()

    def set_range(self, left, right):
        self.axes[0].set_xlim(left, right)
        for line, t, values in self.raw_lines:
            line.set_data(*display_envelope(t, values, left, right))
        self.background = None

    def update(self, index):
        self.index = int(np.clip(index, 0, len(self.trial.time)-1))
        t = float(self.trial.time[self.index])
        pose = self.motion.pose(self.index)
        for line, a, b in zip(self.arm_lines, pose[:-1], pose[1:]):
            line.set_data_3d(*np.stack([a, b]).T)
        for cursor in self.cursors:
            cursor.set_xdata([t, t])
        text = []
        for name in self.trial.default_coordinates:
            if name not in self.trial.coordinates:
                continue
            j = self.trial.coordinates.index(name)
            label = self.trial.coordinate_names[name]
            if self.settings['motion_signal'] == 'velocity':
                text.append(f'{label}角速度  {np.rad2deg(self.trial.velocity[self.index,j]):.2f} °/s')
            else:
                suffix = f'    {self.trial.torque[self.index,j]:.2f} N·m' if self.trial.torque is not None else ''
                text.append(f'{label}  {np.rad2deg(self.trial.angles[self.index,j]):.1f}°' + suffix)
        status = '红色游标与运动姿态同步；原始数据保持不变'
        if 'alignment' in self.settings:
            offset = self.settings['alignment']['overall']['emg_minus_imu_lag_seconds']
            status = f'候选对齐 Δt = {offset:+.2f} s · 缺少共同触发'
            if 'angle_lowpass' in self.settings:
                cutoff = self.settings['angle_lowpass']['cutoff_hz']
                status += f' · 关节角度 {cutoff:.1f} Hz 零相位低通'
            if not np.isfinite(pose).all():
                text = ['当前时刻缺少候选肘角度']
            elif (self.settings['motion_signal'] == 'velocity'
                  and not np.isfinite(self.trial.velocity[self.index, self.trial.coordinates.index('elbow_flexion')])):
                text = ['当前时刻缺少候选角速度']
        self.scene_info.set_text('\n'.join(text))
        self.footer.set_text(f't = {t:.3f} s  ·  {self.index+1:,} / {len(self.trial.time):,}  ·  {status}')
        if self.canvas is not None:
            if self.background is None:
                self.canvas.draw_idle()
            else:
                self.paint()

    def paint(self):
        if self.background is None:
            return
        self.canvas.restore_region(self.background)
        for artist in self.dynamic:
            if artist.axes is None:
                self.figure.draw_artist(artist)
            else:
                artist.axes.draw_artist(artist)
        self.canvas.blit(self.figure.bbox)

    @contextmanager
    def static(self):
        for artist in self.dynamic:
            artist.set_animated(False)
        try:
            yield
        finally:
            for artist in self.dynamic:
                artist.set_animated(True)
            self.background = None

    def save(self, path, dpi=160):
        with self.static():
            self.figure.savefig(path, dpi=dpi, facecolor=self.figure.get_facecolor())
        if self.canvas:
            self.canvas.draw_idle()

    def disconnect(self):
        if self.canvas is not None:
            self.canvas.mpl_disconnect(self.event_id)
