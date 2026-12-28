"""Shared sagittal coordinates, curves and hip-centred walking illustration."""
import numpy as np

from .data import Trial


SIDES = ('Right', 'Left')
COLORS = ('#086C93', '#C15B22')
JOINTS = ('Hip flexion', 'Knee flexion', 'Ankle dorsiflexion')
COORDINATES = ('hip_flexion_r', 'hip_flexion_l', 'knee_flexion_r', 'knee_flexion_l',
               'ankle_dorsiflexion_r', 'ankle_dorsiflexion_l')
COORDINATE_NAMES = dict(zip(COORDINATES, (
    'Right hip flexion', 'Left hip flexion', 'Right knee flexion', 'Left knee flexion',
    'Right ankle dorsiflexion', 'Left ankle dorsiflexion')))
SG_FRAMES, SG_ORDER, IK_HZ = 21, 3, 100


class GaitTrial(Trial):
    @property
    def default_coordinates(self):
        return ['knee_flexion_r']

    @property
    def available_signals(self):
        return ('angle', 'velocity', 'both')


def zero_triplets(angles):
    """Flag the K2MUSE missing-leg convention in right/left order."""
    return (angles.reshape(-1, 3, 2) == 0).all(axis=1)


def angle_derivative(time, angles, method, invalid_legs=None):
    """Differentiate right/left joint pairs within each contiguous valid run."""
    if method == 'sg21':
        from scipy.signal import savgol_filter
        if not np.allclose(np.diff(time), 1/IK_HZ, rtol=0, atol=2e-8):
            raise ValueError('SG21 需要连续的 100 Hz 时间轴')
        half = SG_FRAMES // 2
    elif method != 'gradient':
        raise ValueError(f'未知角速度计算方法 {method}')
    velocity = np.full_like(angles, np.nan, dtype=float)
    for i, column in enumerate(angles.T):
        valid = np.isfinite(column)
        if invalid_legs is not None:
            valid &= ~invalid_legs[:, i % 2]
        edges = np.flatnonzero(np.diff(valid, prepend=False, append=False))
        for start, stop in edges.reshape(-1, 2):
            if method == 'sg21':
                if stop - start < SG_FRAMES:
                    continue
                derivative = savgol_filter(column[start:stop], SG_FRAMES, SG_ORDER,
                                            deriv=1, delta=1/IK_HZ)
                velocity[start+half:stop-half, i] = derivative[half:-half]
            elif stop - start >= 3:
                velocity[start:stop, i] = np.gradient(column[start:stop], time[start:stop], edge_order=2)
    return velocity


class GaitMotion:
    label = '双侧下肢 · 固定骨盆矢状面示意'
    note = ('双侧腿长取受试者记录，大腿和小腿各占一半，足部比例为示意。'
            '髋固定，髋屈曲向前、膝屈曲向后、踝背屈抬趾。支撑与摆动由事件确定。')

    def __init__(self, trial):
        self.trial = trial
        self.valid = np.isfinite(trial.angles.reshape(-1, 3, 2)).all(axis=1)
        self.has_events = trial.dataset == 'K2MUSE'
        if not self.has_events:
            self.lengths = np.ones(2)
            self.note = ('双腿采用等长示意比例，固定髋点，以 GON 的 X 轴角度驱动髋、膝、踝。'
                         '任一关节角缺失时隐藏该侧，文件未提供步态事件。')
            self.zeros = np.zeros_like(self.valid)
            bilateral = np.flatnonzero(self.valid.all(axis=1))
            usable = bilateral if len(bilateral) else np.flatnonzero(self.valid.any(axis=1))
            self.default_index = int(usable[0]) if len(usable) else 0
            return
        self.lengths = np.asarray(trial.leg_lengths)
        self.zeros = zero_triplets(trial.angles)
        self.valid &= ~self.zeros
        self.cutoff = float(trial.metadata['event_cutoff_s'])
        self.cycles = {side: [cycle for cycle in trial.gait_cycles[side] if cycle[0] >= self.cutoff]
                       for side in SIDES}
        # Start on the first frame at or after a strike, never just before it.
        self.default_index = 0
        for side in SIDES:
            for start, _, end in self.cycles[side]:
                i = int(np.searchsorted(trial.time, start))
                if trial.time[i] < end and self.valid[i].all():
                    self.default_index = i
                    return
        usable = np.flatnonzero(self.valid.any(axis=1) & (trial.time >= self.cutoff))
        if len(usable):
            self.default_index = int(usable[0])

    def phase(self, side, t):
        if not self.has_events:
            return None, None
        for start, off, end in self.cycles[side]:
            if start <= t < end:
                return ('Stance' if t < off else 'Swing'), (t-start)/(end-start)
        return None, None

    def pose(self, index):
        """Hip, knee, ankle, heel and toe in the trial's leg-length units (forward, up)."""
        hip, knee, ankle = self.trial.angles[index].reshape(3, 2)
        shank = hip - knee
        angles = np.stack((hip, shank), axis=1)
        segments = np.stack((np.sin(angles), -np.cos(angles)), axis=2)
        points = np.zeros((2, 5, 2))
        points[:, 1:3] = np.cumsum(segments, axis=1) * (.5*self.lengths[:, None, None])
        foot = shank + ankle
        forward = np.column_stack((np.cos(foot), np.sin(foot))) * self.lengths[:, None]
        down = np.column_stack((forward[:, 1], -forward[:, 0]))
        sole = points[:, 2] + .065*down
        points[:, 3] = sole - .065*forward
        points[:, 4] = sole + .21*forward
        points[~self.valid[index]] = np.nan
        return points


def gait_axes(figure, grid, motion, selected, signal):
    """Overlay homologous coordinates and add event tracks where available."""
    trial = motion.trial
    pairs = [(joint, [j for j in (2*i, 2*i+1) if trial.coordinates[j] in selected])
             for i, joint in enumerate(JOINTS)]
    quantities = ('angle', 'velocity') if signal == 'both' else (signal,)
    plots = [(joint, indices, kind) for joint, indices in pairs if indices for kind in quantities]
    heights = [1]*len(plots) + ([.64] if motion.has_events else [])
    rows = grid.subgridspec(len(heights), 1, height_ratios=heights, hspace=.18)
    axes = []
    for row, (joint, indices, kind) in enumerate(plots):
        values, unit = (trial.angles, '°') if kind == 'angle' else (trial.velocity, '°/s')
        ax = figure.add_subplot(rows[row], sharex=axes[0] if axes else None)
        axes.append(ax)
        for j in indices:
            ax.plot(trial.time, np.rad2deg(values[:, j]), color=COLORS[j%2],
                    lw=1.45, ls=('--' if j%2 else '-'), label=SIDES[j%2])
        if signal == 'both':
            name = joint.split()[0]
            if len(indices) == 1:
                name = f'{SIDES[indices[0]%2]} {name.lower()}'
            joint = f'{name} angle' if kind == 'angle' else f'{name} angular velocity'
        dense = len(plots) > 4
        ax.set_ylabel(f'{joint}\n({unit})', rotation=0, ha='right', va='center', fontsize=7 if dense else 8)
        ax.locator_params(axis='y', nbins=2 if dense else 3)
        ax.tick_params(axis='y', labelsize=6 if dense else 7)
    if not motion.has_events:
        return axes
    track = figure.add_subplot(rows[-1], sharex=axes[0])
    axes.append(track)
    for y, (side, color) in enumerate(zip(SIDES, COLORS)):
        stance = [(start, off-start) for start, off, _ in motion.cycles[side]]
        track.broken_barh(stance, (y-.34, .68), facecolors=color, alpha=.24)
        for kind, marker in [('Strike', '^'), ('Off', 'o')]:
            times = [event['time'] for event in trial.events if event['event'] == f'{side}_Foot_{kind}'
                     and trial.time[0] <= event['time'] <= trial.time[-1]]
            track.plot(times, [y]*len(times), linestyle='none', marker=marker, ms=4, color=color,
                       markerfacecolor='white' if kind == 'Off' else color)
    track.set_yticks([0, 1], ['R foot', 'L foot'], fontsize=8)
    track.set_ylim(1.52, -.52)
    track.tick_params(axis='y', length=0)
    return axes


class GaitScene:
    """Fixed scale side view and a live table driven by the same frame as the cursor."""

    def __init__(self, figure, grid, motion, signal, *, highlight_knee=True):
        from matplotlib.patches import Circle, Polygon
        self.motion, self.signal = motion, signal
        self.dynamic = []
        panel = grid.subgridspec(3, 1, height_ratios=[.10, .58, .32], hspace=0)
        header = figure.add_subplot(panel[0])
        header.set_axis_off()
        header.text(0, .72, 'Sagittal view', fontsize=12, weight='bold', color='#203c50')
        header.text(0, .26, 'Fixed pelvis  /  Schematic segment proportions', fontsize=8, color='#50687a')
        ax = self.ax = figure.add_subplot(panel[1])
        ax.set_aspect('equal')
        ax.set_axis_off()
        self.scale = max(motion.lengths)
        self.reset_camera()
        ax.annotate('Forward', xy=(.98, .93), xytext=(.68, .93), xycoords='axes fraction',
                    arrowprops=dict(arrowstyle='->', color='#728694'), va='center',
                    color='#526977', fontsize=8)
        # The pelvis is a stationary reference. There is no measured root trajectory.
        ax.add_patch(Polygon(np.array([[-.11, .16], [.08, .16], [.11, .03], [.04, -.05],
                                      [-.08, -.04], [-.12, .05]]) * self.scale,
                             facecolor='#e0e9ee', edgecolor='#b6c6ce', lw=1.2))
        ax.add_patch(Circle((0, 0), .06*self.scale, color='#b6c6ce'))
        self.legs = []
        table = figure.add_subplot(panel[2])
        table.set_axis_off()
        unit = '°/s' if signal == 'velocity' else '°'
        table.text(0, .89, f'Joint ({unit})', color='#50687a', fontsize=9, weight='bold')
        labels = ['Hip', 'Knee', 'Ankle']
        if motion.has_events:
            labels.extend(['Phase', 'Stride'])
        for row, label in enumerate(labels):
            table.text(0, .74-.14*row, label, color='#415868', fontsize=9)
        for y in (.835, .415):
            table.axhline(y, color='#d3dee4', lw=.9)
        for side, color, x in zip(SIDES, COLORS, (.50, .86)):
            table.text(x, .89, side, ha='center', color=color, fontsize=10, weight='bold')
            cells = [table.text(x, .74-.14*row, '', ha='center', color=color, fontsize=9,
                                animated=True) for row in range(len(labels))]
            if highlight_knee and signal == 'both' and side == 'Right':
                cells[1].set_weight('bold')
            patches = [ax.add_patch(Polygon(np.zeros((3, 2)), color=color, alpha=.24, animated=True))
                       for _ in range(3)]
            leg, = ax.plot([], [], lw=2.3, color=color, marker='o', ms=7, markerfacecolor='white',
                           markeredgewidth=2, ls='-' if side == 'Right' else '--', animated=True)
            sole, = ax.plot([], [], color=color, solid_capstyle='round', animated=True)
            self.legs.append((patches, leg, sole, cells))
            self.dynamic.extend([*patches, sole, leg, *cells])
        self.knee_ring = None
        if highlight_knee and signal == 'both':
            self.knee_ring, = ax.plot([], [], marker='o', ms=14, markerfacecolor='none',
                                      markeredgewidth=1.2, color=COLORS[0], animated=True)
            self.dynamic.append(self.knee_ring)

    def reset_camera(self):
        self.ax.set_xlim(-.86*self.scale, .96*self.scale)
        self.ax.set_ylim(-1.18*self.scale, .20*self.scale)

    def update(self, index):
        trial = self.motion.trial
        t = trial.time[index]
        pose = self.motion.pose(index)
        values = trial.velocity if self.signal == 'velocity' else trial.angles
        if self.knee_ring is not None:
            self.knee_ring.set_visible(bool(self.motion.valid[index, 0]))
            self.knee_ring.set_data(*pose[0, 1:2].T)
        for i, (patches, leg, sole, cells) in enumerate(self.legs):
            phase, fraction = self.motion.phase(SIDES[i], t)
            q = np.rad2deg(values[index, i::2])
            for cell, value in zip(cells, q):
                cell.set_text(f'{value:.1f}' if np.isfinite(value) else '—')
            if self.motion.has_events:
                cells[3].set_text(phase or '—')
                cells[4].set_text(f'{100*fraction:.0f}%' if fraction is not None else '—')
            visible = bool(self.motion.valid[index, i])
            for artist in [*patches, leg, sole]:
                artist.set_visible(visible)
            if not visible:
                continue
            points = pose[i]
            leg.set_data(*points[:3].T)
            sole.set_data(*points[3:].T)
            sole.set_linewidth(5 if phase == 'Stance' else 2)
            for j, (wide, narrow) in enumerate(((.15, .08), (.09, .044))):
                a, b = points[j:j+2]
                dx, dy = b-a
                normal = np.array([-dy, dx])
                patches[j].set_xy([a+wide*normal, b+narrow*normal,
                                   b-narrow*normal, a-wide*normal])
            ankle, heel, toe = points[2:]
            patches[2].set_xy([heel, ankle-.15*(toe-heel), ankle+.16*(toe-heel), toe])
