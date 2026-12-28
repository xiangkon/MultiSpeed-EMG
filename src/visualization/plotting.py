"""Shared desktop/PNG layout and fast synchronized cursor updates."""
from contextlib import contextmanager

import matplotlib
from matplotlib import font_manager
import numpy as np

from .motion import body_reference
from .gait import GaitTrial, GaitScene, gait_axes, COLORS as side_colors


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
    # Keep NaN separators as well as the peaks on either side of each gap.
    valid = np.isfinite(values)
    edges = np.union1d(np.linspace(0, len(t), bins + 1, dtype=int),
                       np.flatnonzero(valid[1:] != valid[:-1]) + 1)
    # Equal-width bins can be reduced together, retaining the original sample order.
    lengths = np.diff(edges)
    indices = np.empty((len(lengths), 2), dtype=int)
    for size in np.unique(lengths):
        group = lengths == size
        starts = edges[:-1][group]
        blocks = values[starts[:, None] + np.arange(size)]
        indices[group, 0] = starts + blocks.argmin(axis=1)
        indices[group, 1] = starts + blocks.argmax(axis=1)
    indices.sort(axis=1)
    indices = indices.ravel()
    return t[indices], values[indices]


def window_limits(time_axis, t, width):
    left = max(float(time_axis[0]), min(t-width/2, float(time_axis[-1])-width))
    return left, min(left+width, float(time_axis[-1]))


class SynchronizedPlot:
    def __init__(self, figure, trial, motion, channels=None, mode='wave',
                 motion_signal=None, unified=False, raw=False, coordinates=None, overlay2000=False,
                 bandpass=False):
        self.figure, self.trial, self.motion = figure, trial, motion
        self.gait = None
        walking = isinstance(trial, GaitTrial)
        baetens = trial.dataset == 'Baetens-2026'
        self.bham = trial.dataset == 'BHaM_2026'
        motion_signal = motion_signal or ('both' if walking or self.bham else 'angle')
        if walking and channels is None:
            channels = trial.knee_channels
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
            'K2MUSE': '固定髋点，双侧腿长按受试者记录，节段比例为示意',
            'Baetens-2026': '固定髋点，左右腿等长，节段采用示意比例',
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
        if self.bham:
            self.settings.update(speed=trial.metadata['speed'], velocity_source='Velocity',
                                 joint_smoothing=trial.smoothed, preprocessing=trial.metadata.get('preprocessing'),
                                 p95_uV=trial.metadata.get('p95_uV'),
                                 body_reference=motion.note, emg_hz=3000, joint_hz=3000,
                                 trial_ids=trial.metadata['trial_ids'].tolist())
        if imu_preview:
            self.settings['alignment'] = trial.metadata['alignment']
            if trial.metadata.get('angle_lowpass'):
                self.settings['angle_lowpass'] = trial.metadata['angle_lowpass']
        if walking:
            self.settings.update(trial_id=trial.metadata['trial_id'],
                                 velocity_method=trial.velocity_method, velocity_source=trial.velocity_source,
                                 muscle_names=[trial.channel_names[c] for c in self.channels])
            if motion.has_events:
                self.settings.update(event_cutoff_s=motion.cutoff,
                                     leg_lengths_m=dict(zip(('Right', 'Left'), trial.leg_lengths)))
            if baetens:
                self.settings.update(status=trial.metadata['status'], speed=trial.metadata['speed'],
                                     emg_hz=1000, gon_hz=100, alignment='Shared first sample, no timestamps')
        self.axes, self.cursors, self.dynamic, self.raw_lines = [], [], [], []
        self.scroll_width, self.scrolling_artists = None, []
        self.index, self.background, self.canvas = 0, None, None
        figure.clear()
        figure.set_facecolor('#fbfcfd')
        channel_labels = ([f'CH{i + 1}' for i in range(len(trial.channels))]
                          if imu_preview else trial.channels)
        left_margin = .035 if walking else .055
        motion_height = max(1.8, .85*len(self.selected_coordinates))
        if self.bham:
            motion_height = 6 if motion_signal == 'both' else 3
        if walking:
            motion_height = max(3.1, 5.6 - .36*(len(self.channels)-8))
            if motion_signal == 'both' and len(self.selected_coordinates) > 2:
                motion_height = max(motion_height, 7.)
        grid = figure.add_gridspec(2, 2, width_ratios=[1, 2.05],
                                  height_ratios=[motion_height, 6],
                                  left=left_margin, right=.975 if walking or (self.bham and mode != 'heat') else .92,
                                  top=.90 if walking else .93, bottom=.085 if walking else .075,
                                  hspace=.20 if walking else .25 if imu_preview else .34,
                                  wspace=.34 if walking else .22)
        if walking:
            self.gait = GaitScene(figure, grid[:, 0], motion, motion_signal,
                                  highlight_knee=not baetens or 'knee_flexion_r' in self.selected_coordinates)
            self.scene = self.gait.ax
            self.dynamic.extend(self.gait.dynamic)
            self.axes = gait_axes(figure, grid[0, -1], motion, self.selected_coordinates, motion_signal)
            anchor = self.axes[0]
        else:
            self.scene = figure.add_subplot(grid[:, 0], projection='3d')
            self.build_scene()
            anchor = self.build_motion_axes(grid[0, -1], motion_signal)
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
            edges = [0, *trial.metadata['gap_indices'], len(trial.time)] if self.bham else [0, len(trial.time)]
            for left, right in zip(edges, edges[1:]):
                image = ax.imshow(values[:, left:right], aspect='auto', origin='upper', interpolation='nearest',
                                  extent=[trial.time[left] - dt/2, trial.time[right-1] + dt/2,
                                          len(self.channels)-.5, -.5], cmap='viridis',
                                  vmin=float(values.min()), vmax=float(values.max()))
            ax.set_yticks(range(len(self.channels)), [
                channel_labels[c] if self.bham else f'{channel_labels[c]} {trial.channel_names[c]}'
                for c in self.channels], fontsize=7)
            label = '肌电包络热图' if imu_preview else '处理后肌电'
            if self.bham:
                label = 'sEMG heatmap'
            ax.set_title(f'{label} · {trial.emg_unit}', fontsize=9, loc='left')
            # A dedicated outer inset avoids shrinking the shared time-axis width.
            color_ax = ax.inset_axes([1.025, .12, .018, .76])
            figure.colorbar(image, cax=color_ax, label=trial.emg_unit)
        else:
            sub = bottom.subgridspec(len(self.channels), 1, hspace=.14)
            source_t, source_values = (trial.raw_emg() if raw else trial.bandpass
                                       if bandpass else trial.processed_emg())
            if self.bham:
                source_t, source_values = trial.display_samples(source_values)
            common = source_values[:, self.channels]
            finite = common[np.isfinite(common)]
            limits = (float(finite.min()), float(finite.max())) if finite.size else (-1., 1.)
            if derived is not None:
                derived_t, derived_values = derived
                visible = derived_values[(derived_t >= trial.time[0]) & (derived_t <= trial.time[-1])][:, self.channels]
                limits = min(limits[0], float(visible.min())), max(limits[1], float(visible.max()))
            for row, channel in enumerate(self.channels):
                ax = figure.add_subplot(sub[row], sharex=anchor)
                self.axes.append(ax)
                t, y = display_envelope(source_t, source_values[:, channel], trial.time[0], trial.time[-1])
                color = ('#23796f' if baetens
                         else side_colors[int(trial.channel_names[channel].startswith('LT '))] if walking
                         else '#3278a5' if overlay2000 else EMG_COLORS[channel])
                line, = ax.plot(t, y, color=color, lw=1 if overlay2000 else .65,
                                label='sEMG envelope' if self.bham and not raw else
                                'Raw EMG' if walking or self.bham else '100 Hz（原发布）' if overlay2000 else '肌电')
                if derived is not None:
                    display_t, display_y = display_envelope(derived_t, derived_values[:,channel],
                                                           trial.time[0], trial.time[-1])
                    derived_line, = ax.plot(display_t, display_y, color='#d0783b', lw=.9,
                                            ls='--', alpha=.9, label='2000 Hz（新预处理）')
                    self.raw_lines.append((derived_line, derived_t, derived_values[:,channel]))
                if raw or trial.processed is not None:
                    self.raw_lines.append((line, source_t, source_values[:, channel]))
                ylabel = (trial.channel_label(channel) if walking
                          else f'{channel_labels[channel]}\n{trial.channel_names[channel]}')
                if self.bham:
                    muscle = trial.channels[channel]
                    ylabel = 'BIC\nBiceps' if muscle == 'BIC' else 'TRIlong\nTriceps long head'
                    line.set_color({'BIC': '#207798', 'TRIlong': '#865487'}[muscle])
                ax.set_ylabel(ylabel,
                              rotation=0, ha='right', va='center', fontsize=7)
                ax.tick_params(axis='y', labelsize=6, pad=1)
                ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2))
                if walking:
                    # A single symmetric range label stays legible even with 13 rows.
                    samples = source_values[:, channel]
                    finite = samples[np.isfinite(samples)]
                    extent = (max(abs(x) for x in limits) if unified else
                              np.abs(finite).max() if len(finite) else 0)
                    # Baetens keeps the original sub-unit amplitudes.
                    bound = (float(f'{1.05*extent:.2g}') if baetens and extent > 0
                             else max(1, int(np.ceil(1.05*extent))))
                    ax.set_ylim(-bound, bound)
                    ax.set_yticks([0], [f'±{bound:g}'])
                elif unified:
                    pad = max((limits[1]-limits[0])*.08, 1e-6)
                    ax.set_ylim(limits[0]-pad, limits[1]+pad)
                if row == 0:
                    label = {'raw': '原始肌电', 'bandpass': '20–450 Hz 带通肌电',
                             'processed': '肌电包络' if imu_preview else '处理后肌电'}[emg_mode]
                    title = ('100 / 2000 Hz 处理后肌电对照 · MVC 归一化值' if overlay2000
                             else f'{label} · {self.settings["emg_unit"]}')
                    if self.bham:
                        title = ('Raw sEMG  /  V  /  3,000 Hz' if raw else
                                 'sEMG envelope  /  Within-subject P95  /  3,000 Hz')
                    elif baetens:
                        title = 'Raw sEMG  /  1,000 Hz  /  Unit and side unspecified     ·     ± full scale'
                    elif walking:
                        title = 'Raw sEMG  /  μV  /  2,000 Hz     ·     ± full scale'
                    ax.set_title(title, loc='left', fontsize=9, pad=6 if walking else 8)
                    if overlay2000:
                        ax.legend(loc='upper right', ncols=2, fontsize=6.5, frameon=False)
        for ax in self.axes:
            if self.bham:
                for start in trial.metadata['trial_starts'][1:]:
                    ax.axvline(trial.time[start], color='#637786', lw=.8, ls='--', alpha=.65)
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
        if self.bham:
            heading = 'Elbow motion' if motion.connected else 'Dynamometer disconnected'
            heading += (f"  /  {trial.metadata['preprocessing']['joint_lowpass_hz']} Hz low-pass"
                        if trial.smoothed else '  /  Raw joint channels')
        if walking:
            heading = {'angle': 'Joint angles', 'velocity': 'Angular velocity',
                       'both': 'Angle and angular velocity'}[motion_signal] + '  /  100 Hz'
            if motion_signal != 'angle':
                heading += '  /  ' + {'sg21': 'SG 21 (cubic)', 'gradient': 'Finite differences',
                                      'source': 'GON AngleDX'}[trial.velocity_method]
            x = anchor.get_position().x0
            figure.text(x, .917, 'Right   ━', color=side_colors[0], weight='bold')
            figure.text(x+.08, .917, 'Left   - - -', color=side_colors[1], weight='bold')
            if motion.has_events:
                legend = '▲  Foot strike      ○  Foot off      Shading  =  stance'
            elif motion_signal != 'angle' and trial.velocity_method == 'sg21':
                legend = 'Gaps indicate missing data or incomplete SG windows'
            else:
                legend = 'Gaps indicate missing data'
            figure.text(.975, .917, legend, ha='right', color='#415868', fontsize=8)
        figure.suptitle(f'{trial.dataset} · {trial.title}  |  {heading}',
                       x=left_margin, ha='left', fontsize=12 if walking else 14, color='#263c4b')
        self.footer = figure.text(left_margin, .025, '', fontsize=8, color='#607581', animated=True)
        self.dynamic.append(self.footer)
        if walking:
            # The moving labels are all Latin text. Avoid CJK font fallback on every frame.
            for label in [*self.dynamic, *self.axes[-1].get_xticklabels()]:
                if isinstance(label, matplotlib.text.Text):
                    label.set_fontfamily('DejaVu Sans')

    def build_motion_axes(self, grid, motion_signal):
        trial, figure = self.trial, self.figure
        if self.bham:
            signals = ('angle', 'velocity') if motion_signal == 'both' else (motion_signal,)
            rows = grid.subgridspec(len(signals), 1, hspace=.19)
            for row, signal in enumerate(signals):
                angle = signal == 'angle'
                values = trial.angles if angle else trial.velocity
                times, y = trial.display_samples(np.rad2deg(values[:, 0]))
                ax = figure.add_subplot(rows[row], sharex=self.axes[0] if row else None)
                self.axes.append(ax)
                line, = ax.plot(*display_envelope(times, y, times[0], times[-1]),
                                color='#ba602d' if angle else '#258274', lw=1)
                self.raw_lines.append((line, times, y))
                ax.set_ylabel('Position\n(°)' if angle else 'Velocity\n(°/s)',
                              rotation=0, ha='right', va='center', fontsize=8)
                ax.tick_params(axis='y', labelsize=8)
            return self.axes[0]
        motion_grid = grid.subgridspec(len(self.selected_coordinates), 1, hspace=.22)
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
        return anchor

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
        if self.bham:
            ax.set_axis_off()
        ax.set_title('Elbow schematic' if self.bham else '人体参照与上肢运动', fontsize=11, pad=35)
        self.arm_lines = [ax.plot([], [], [], color=color, lw=width, marker='o',
                                  markersize=6, solid_capstyle='round', animated=True)[0]
                          for color, width in [('#728b9a', 8), ('#3278a5', 7), ('#c89e75', 5)]]
        self.dynamic.extend(self.arm_lines)
        self.scene_info = self.figure.text(.06, .16 if self.bham else .18, '', fontsize=9,
                                           color='#314957', va='top', animated=True)
        self.dynamic.append(self.scene_info)
        # Fixed explanatory note is deliberately visible in exported images.
        note = self.motion.label + ('\n灰色：首帧实测标记参照；彩色：右上肢标记'
                                    if self.trial.dataset == 'ULTra-MoCap'
                                    else '\n灰色：静止人体比例示意；彩色：运动侧上肢')
        if self.bham:
            note = 'Biodex position  /  Fixed shoulder' if self.motion.connected else 'No elbow tracking'
        ax.text2D(.0, 1.025, note, transform=ax.transAxes, fontsize=7, color='#8b674c', va='bottom')
        self.figure.text(.06, .12, self.motion.note.replace('；', '；\n').replace('。', '。\n').strip(),
                         fontsize=7, color='#8b674c', va='top')

    def reset_camera(self):
        if self.gait:
            self.gait.reset_camera()
            return
        self.scene.view_init(elev=10, azim=-60)
        for setter, limits in zip((self.scene.set_xlim, self.scene.set_ylim, self.scene.set_zlim), self.limits):
            setter(*limits)

    def attach(self, canvas):
        self.canvas = canvas
        self.event_id = canvas.mpl_connect('draw_event', self.after_draw)
        canvas.draw()

    def after_draw(self, event):
        if event.canvas.is_saving():
            return
        self.background = self.canvas.copy_from_bbox(self.figure.bbox)
        self.paint()

    def configure_scroll(self, width):
        """Only the time-dependent artists move. Keep the frame, labels and y scales cached."""
        for artist in self.scrolling_artists:
            artist.set_animated(False)
        self.scrolling_artists.clear()
        self.scroll_width = width
        for ax in self.axes:
            ax.grid(width is None, axis='x')
            ax.tick_params(axis='x', bottom=width is None or ax is self.axes[-1])
            if width is not None:
                self.scrolling_artists.extend(ax.collections)
                self.scrolling_artists.extend(line for line in ax.lines if line not in self.cursors)
        # The axes share absolute seconds. Draw ticks on the bottom axis only.
        if width is not None:
            self.scrolling_artists.append(self.axes[-1].xaxis)
            for artist in self.scrolling_artists:
                artist.set_animated(True)
        self.background = None

    def scroll_to(self, t, width):
        """Prepare a stable peak-preserving trace once per width, then translate the view."""
        start, end = self.trial.time[[0, -1]]
        if end-start <= width:
            if self.scroll_width is not None or self.axes[0].get_xlim() != (start, end):
                self.set_range(start, end)
            return
        if width != self.scroll_width:
            self.configure_scroll(width)
            bins = int(np.ceil(1400 * (end-start) / width))
            for line, times, values in self.raw_lines:
                line.set_data(*display_envelope(times, values, start, end, bins=bins))
        limits = window_limits(self.trial.time, t, width)
        if self.axes[0].get_xlim() != limits:
            self.axes[0].set_xlim(*limits)

    def set_range(self, left, right):
        if self.scroll_width is not None:
            self.configure_scroll(None)
        self.axes[0].set_xlim(left, right)
        for line, t, values in self.raw_lines:
            line.set_data(*display_envelope(t, values, left, right))
        self.background = None

    def update(self, index):
        self.index = int(np.clip(index, 0, len(self.trial.time)-1))
        t = float(self.trial.time[self.index])
        for cursor in self.cursors:
            cursor.set_xdata([t, t])
        if self.gait:
            self.gait.update(self.index)
            status = (f'Stride labels from {self.motion.cutoff:g} s' if self.motion.has_events
                      else 'EMG and GON aligned at first sample')
            if self.settings['motion_signal'] == 'both' and 'knee_flexion_r' in self.selected_coordinates:
                j = self.trial.coordinates.index('knee_flexion_r')
                q = np.rad2deg(self.trial.angles[self.index, j])
                v = np.rad2deg(self.trial.velocity[self.index, j])
                angle = f'{q:.1f}°' if np.isfinite(q) else '—'
                speed = f'{v:.1f}°/s' if np.isfinite(v) else '—'
                status = f'Right knee  {angle}  /  {speed}    ·    {status}'
            for i, side in enumerate(('Right', 'Left')):
                if not self.motion.valid[self.index, i]:
                    reason = 'all three angles zero' if self.motion.zeros[self.index, i] else 'missing angles'
                    status += f'    /    {side} leg hidden ({reason})'
                elif abs(self.trial.angles[self.index, 4+i]) > np.pi/2:
                    status += f'    /    {side} ankle outside ±90°'
        else:
            status = self.update_arm()
        self.footer.set_text(f't = {t:.3f} s  ·  {self.index+1:,} / {len(self.trial.time):,}  ·  {status}')
        if self.canvas is not None:
            if self.background is None:
                self.canvas.draw_idle()
            else:
                self.paint()

    def update_arm(self):
        pose = self.motion.pose(self.index)
        for line, a, b in zip(self.arm_lines, pose[:-1], pose[1:]):
            line.set_data_3d(*np.stack([a, b]).T)
        if self.bham:
            meta = self.trial.metadata
            i = np.searchsorted(meta['trial_starts'], self.index, side='right') - 1
            angle = np.rad2deg(self.trial.angles[self.index, 0])
            velocity = np.rad2deg(self.trial.velocity[self.index, 0])
            self.scene_info.set_text(f'Position  {angle:.1f}°     Velocity  {velocity:.1f}°/s'
                                     if self.motion.connected else 'Joint channels unverified')
            return f"Trial {meta['trial_ids'][i]}    ·    Dashed lines mark trial boundaries"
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
        return status

    def paint(self):
        if self.background is None:
            return
        self.canvas.restore_region(self.background)
        for artist in self.scrolling_artists + self.dynamic:
            if artist.axes is None:
                self.figure.draw_artist(artist)
            else:
                artist.axes.draw_artist(artist)
        self.canvas.blit()

    @contextmanager
    def static(self):
        artists = self.scrolling_artists + self.dynamic
        for artist in artists:
            artist.set_animated(False)
        try:
            yield
        finally:
            for artist in artists:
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
