"""Explicit schematic geometry and optional OpenSim forward kinematics."""
import importlib.util

import numpy as np

from .gait import GaitMotion, GaitTrial


def body_reference(shoulder, height_cm, lengths):
    """Stationary standing silhouette anchored to the first moving shoulder.

    Metadata height is cm; all other body proportions are illustrative.
    Display X is forward, Y points toward the opposite shoulder, Z is up.
    """
    height = float(height_cm) / 100
    if not np.isfinite(height) or height <= 0:
        raise ValueError('人体参照需要有效的身高（cm）')
    shoulder = np.asarray(shoulder, dtype=float)
    width = .22*height
    center = shoulder + [0, width/2, 0]
    pelvis = center + [0, 0, -.29*height]
    hip_width = .15*height
    other = shoulder + [0, width, 0]
    arm, forearm, hand = lengths
    chains = {
        'shoulders': np.array([shoulder, other]),
        'spine': np.array([center, pelvis]),
        'hips': np.array([pelvis+[0,-hip_width/2,0], pelvis+[0,hip_width/2,0]]),
        'other_arm': np.array([other, other+[0,.015,-arm],
                               other+[0,.025,-(arm+forearm)],
                               other+[0,.025,-(arm+forearm+hand)]])}
    for name, side in [('right_leg', -1), ('left_leg', 1)]:
        hip = pelvis+[0, side*hip_width/2, 0]
        knee = hip+[0, side*.015*height, -.245*height]
        ankle = knee+[0, 0, -.245*height]
        chains[name] = np.array([hip, knee, ankle, ankle+[.10*height, 0, 0]])
    head_center = center + [0, 0, .115*height]
    chains['neck'] = np.array([center, head_center-[0,0,.065*height]])
    torso = np.array([shoulder, other, pelvis+[0,hip_width/2,0], pelvis+[0,-hip_width/2,0]])
    # Two perpendicular outline ellipses make the head readable in 3D.
    a = np.linspace(0, 2*np.pi, 48)
    chains['head_front'] = head_center + np.column_stack([np.zeros_like(a), .055*height*np.cos(a), .075*height*np.sin(a)])
    chains['head_side'] = head_center + np.column_stack([.05*height*np.cos(a), np.zeros_like(a), .075*height*np.sin(a)])
    chains['nose'] = np.array([head_center+[.045*height,0,.015*height], head_center+[.065*height,0,0]])
    return chains, torso


def planar_arm_pose(lengths, shoulder, elbow):
    directions = np.array([shoulder, shoulder + elbow, shoulder + elbow])
    segments = np.column_stack((np.sin(directions), np.zeros(3), -np.cos(directions)))
    return np.vstack([np.zeros(3), np.cumsum(segments * lengths[:, None], axis=0)])


class SchematicMotion:
    """Planar illustration; lengths from metadata, no inferred 3D rotations."""
    label = '矢状面示意 · 非 OpenSim 重建'

    def __init__(self, trial):
        self.trial = trial
        lengths = trial.metadata['measures']
        self.lengths = np.array([lengths[key] for key in ('arm', 'forearm', 'hand')], dtype=float)
        if not np.isfinite(self.lengths).all() or np.any(self.lengths <= 0):
            raise ValueError('无效的节段长度')
        self.note = ('SJ：肩角固定为 0°；腕固定；节段长度按元数据米制解释。' if trial.path.parent.name == 'SJ'
                     else '仅用 shoulder_elv 与 elbow_flexion；其余坐标不参与此平面示意。')

    def pose(self, index):
        q = dict(zip(self.trial.coordinates, self.trial.angles[index]))
        shoulder, elbow = q.get('shoulder_elv', 0.), q['elbow_flexion']
        return planar_arm_pose(self.lengths, shoulder, elbow)


class ElbowImuMotion:
    """Illustrate the estimated elbow angle on a fixed-shoulder planar arm."""
    label = 'IMU 肘屈伸动画 · 姿态示意'
    note = '肩与腕固定，人体尺寸采用示意比例。缺少候选肘角度时隐藏彩色手臂。'
    height_cm = 170
    lengths = np.array([.30, .26, .17])

    def __init__(self, trial):
        self.elbow = trial.angles[:, trial.coordinates.index('elbow_flexion')]
        valid = np.flatnonzero(np.isfinite(self.elbow))
        self.default_index = int(valid[0])
        limits = [self.elbow[valid].min(), self.elbow[valid].max()]
        self.scene_points = np.concatenate([
            planar_arm_pose(self.lengths, 0., angle) for angle in np.linspace(*limits, 80)
        ])

    def reference(self):
        return body_reference(np.zeros(3), self.height_cm, self.lengths)

    def pose(self, index):
        if not np.isfinite(self.elbow[index]):
            return np.full((4, 3), np.nan)
        return planar_arm_pose(self.lengths, 0., self.elbow[index])


class BhamMotion(ElbowImuMotion):
    label = 'Biodex elbow schematic'
    note = 'Position drives flexion with a fixed shoulder and wrist.\nSegment lengths are illustrative.'

    def __init__(self, trial):
        self.connected = trial.metadata['speed'] != 'Metronome'
        if self.connected:
            super().__init__(trial)
        else:
            self.label = 'Metronome only'
            self.note = 'Dynamometer arm disconnected.\nJoint channels do not measure elbow motion.'

    def pose(self, index):
        if not self.connected:
            return np.full((4, 3), np.nan)
        return super().pose(index)


class OpenSimMotion:
    """Use OpenSim's own constraint assembly and scaled model body frames."""
    label = 'OpenSim 模型驱动 · 骨架示意'

    def __init__(self, trial):
        import opensim
        self.osim, self.trial = opensim, trial
        self.model = opensim.Model(str(trial.path.parents[1] / 'scaledModel.osim'))
        self.model.setUseVisualizer(False)
        self.state = self.model.initSystem()
        self.coordinates = self.model.getCoordinateSet()
        self.bodies = self.model.getBodySet()
        # Elbow origin is on ulna; wrist on proximal_row; shoulder on humerus.
        for name in ('humerus', 'ulna', 'proximal_row', 'hand'):
            self.bodies.get(name)
        self.hand_length = float(trial.metadata['measures']['hand'])
        self.note = ('未提供的坐标采用模型默认值；耦合约束由 OpenSim 装配。'
                     '手端为手体局部 −Y 方向的长度示意，不是测量标记。')

    def pose(self, index):
        for name, value in zip(self.trial.coordinates, self.trial.angles[index]):
            self.coordinates.get(name).setValue(self.state, float(value), False)
        self.model.assemble(self.state)
        self.model.realizePosition(self.state)
        points = []
        for body in ('humerus', 'ulna', 'proximal_row'):
            v = self.bodies.get(body).getPositionInGround(self.state)
            points.append([v.get(i) for i in range(3)])
        tip = self.bodies.get('hand').findStationLocationInGround(
            self.state, self.osim.Vec3(0, -self.hand_length, 0))
        points.append([tip.get(i) for i in range(3)])
        # Display OpenSim X/Y/Z as X/−Z/Y, preserving right handedness and vertical up.
        array = np.asarray(points)
        return array[:, [0, 2, 1]] * [1, -1, 1]


def create_motion(trial, backend='auto'):
    if trial.dataset == 'BHaM_2026':
        if backend not in ('auto', 'schematic'):
            raise ValueError('BHaM_2026 支持 --motion auto 或 schematic')
        return BhamMotion(trial)
    if isinstance(trial, GaitTrial):
        if backend not in ('auto', 'schematic'):
            raise ValueError(f'{trial.dataset} 双侧下肢示意支持 --motion auto 或 schematic')
        return GaitMotion(trial)
    if trial.dataset == 'Elbow-EMG-IMU':
        if backend not in ('auto', 'schematic'):
            raise ValueError('Elbow-EMG-IMU 使用候选肘角度驱动示意动画，请选择 --motion auto 或 schematic')
        return ElbowImuMotion(trial)
    if trial.dataset == 'ULTra-MoCap':
        if backend not in ('auto', 'markers'):
            raise ValueError('ULTra-MoCap 使用实测标记动画，请选择 --motion auto 或 markers；Quesada 模型/平面参数不适用')
        from .ultra import MarkerMotion
        return MarkerMotion(trial)
    if backend == 'markers':
        raise ValueError('标记动画仅适用于 ULTra-MoCap')
    if backend == 'opensim' or (backend == 'auto' and importlib.util.find_spec('opensim')):
        return OpenSimMotion(trial)
    return SchematicMotion(trial)
