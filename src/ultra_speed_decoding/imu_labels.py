"""Export split-local IMU elbow angles on the frozen ULTra kinematics clock."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.preprocessing import ultra_imu
from src.preprocessing.emg import sha256
from .data import SPEEDS, SPLITS, configured_path, read_json, write_json
from .lowpass_labels import ANGLE_COLUMN, aligned_indices, angle_path


IMU_FILTER = dict(cutoff_hz=3., order=4, scope='split_local', phase='zero_phase')
TARGET_NAME = 'IMU 3 Hz'


def split_signals(frames, signals, part):
    time = (frames - 1) / ultra_imu.FS
    expected = part['start_time'] + np.arange(part['ik_segment_samples']) / ultra_imu.FS
    indices = aligned_indices(time, expected)
    if (not np.all(np.diff(indices) == 1)
            or not np.isclose(expected[-1] + 1/ultra_imu.FS, part['stop_time_exclusive'],
                              atol=1e-8, rtol=0)):
        raise ValueError('Frozen split does not match the IMU frame clock')
    acceleration, gyro = ultra_imu.resample_imu(signals[indices[0]:indices[-1]+1])
    return time[indices], acceleration, gyro


def trial_angles(imu_source, parts):
    frames, signals = ultra_imu.read_imu(imu_source)
    time, acceleration, gyro = split_signals(frames, signals, parts['train'])
    bias, rest = ultra_imu.gyro_bias(acceleration, gyro, len(time))
    gravity = ultra_imu.lowpass(acceleration, 2)
    boundary = parts['train']['cycle_boundaries_seconds'][1]
    stop = np.searchsorted(time, boundary + 1e-8)
    cycle = slice(0, stop)
    axes = ultra_imu.hinge_axes(gyro-bias, gravity, cycle)
    angle, corrected = ultra_imu.relative_angle(gyro-bias, gravity, axes, cycle)
    direction = ultra_imu.flexion_sign(angle, 0, stop)
    result = {'train': (time, direction * (angle-angle[0]))}
    use_gravity = {'train': corrected}
    bias_start = None if rest is None else float(time[rest])
    for split in ('validation', 'test'):
        time, acceleration, gyro = split_signals(frames, signals, parts[split])
        gravity = ultra_imu.lowpass(acceleration, 2)
        # Initialize the relative gravity phase from this split's first half-second.
        angle, corrected = ultra_imu.relative_angle(
            gyro-bias, gravity, axes, slice(0, ultra_imu.FS//2))
        result[split] = (time, direction * (angle-angle[0]))
        use_gravity[split] = corrected
    calibration = dict(axis_upper_arm_S4=(direction*axes[0]).tolist(),
                       axis_forearm_S3=(direction*axes[1]).tolist(),
                       gyro_bias_rad_s=bias.tolist(), bias_window_start_s=bias_start,
                       gravity_correction_used=use_gravity)
    return result, calibration


def export_imu_angles(spec, dataset_path, data):
    if spec['filter'] != IMU_FILTER or data['config']['kinematic_rate_hz'] != ultra_imu.FS:
        raise ValueError('Expected the split-local 3 Hz ULTra IMU protocol at 100 Hz')
    root = configured_path(spec['angle_output_root'])
    source_root = Path(data['data_root'])
    manifest_path = root/'manifest.json'
    paths = {}
    for subject in data['subjects']:
        for speed in SPEEDS:
            trial = data['scope'][subject][speed]['trial']
            relative = angle_path(data, subject, speed, IMU_FILTER['cutoff_hz']).as_posix()
            source = Path(subject)/'Elbow Flexion'/'IMU'/f'{trial}.csv'
            paths[relative] = (source, data['scope'][subject][speed]['splits'])
    identity = dict(
        schema=1, status='complete', filter=IMU_FILTER, target_name=TARGET_NAME,
        dataset_fingerprint=data['fingerprint'], dataset_manifest_sha256=sha256(dataset_path),
        angle_unit='deg', source_units={'acceleration': 'mm/s^2', 'gyroscope': 'deg/s'},
        calibration_scope='axes and polarity from first train cycle, bias from quiet train window',
        angle_reference='relative angle zero at each split start',
        producer_sha256={'imu_labels.py': sha256(Path(__file__)),
                         'ultra_imu.py': sha256(Path(ultra_imu.__file__))},
        sources={source.as_posix(): sha256(source_root/source) for source, _ in paths.values()},
    )
    if root.exists():
        manifest = read_json(manifest_path)
        if (any(manifest.get(key) != value for key, value in identity.items())
                or set(manifest['files']) != set(paths)
                or any(sha256(root/name) != digest for name, digest in manifest['files'].items())):
            raise ValueError(f'IMU export differs from its frozen specification: {root}')
        return manifest_path, manifest

    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.ultra_imu_angles_', dir=root.parent) as tmp:
        staging = Path(tmp)/'angles'
        files, calibrations = {}, {}
        for name, (source, parts) in paths.items():
            path = source_root/source
            angles, calibration = trial_angles(path, parts)
            if sha256(path) != identity['sources'][source.as_posix()]:
                raise ValueError(f'IMU source changed during export: {path}')
            destination = staging/name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(('split', 'time_s', ANGLE_COLUMN))
                for split in SPLITS:
                    time, angle = angles[split]
                    if not np.isfinite(angle).all():
                        raise ValueError(f'Nonfinite IMU angle: {name}/{split}')
                    writer.writerows((split, f'{t:.2f}', y) for t, y in zip(time, angle))
            files[name] = sha256(destination)
            calibrations[name] = calibration
        manifest = dict(**identity, files=files, calibration=calibrations)
        write_json(staging/'manifest.json', manifest)
        staging.rename(root)
    return manifest_path, manifest
