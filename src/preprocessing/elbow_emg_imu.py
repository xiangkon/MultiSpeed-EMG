"""Preprocess the zero-load Elbow-EMG-IMU recordings."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, find_peaks, savgol_filter, sosfiltfilt
from scipy.spatial.transform import Rotation, Slerp

from .emg import envelope, sha256


EMG_FILTER = {
    'sample_rate_hz': 2000,
    'bandpass_hz': [20, 450],
    'bandpass_order': 4,
    'lowpass_hz': 3,
    'lowpass_order': 4,
}
CHANNELS = ('biceps_brachii', 'brachialis', 'brachioradialis', 'triceps_brachii')
KINEMATICS_HZ = 100
JOINT_ANGLE_LOWPASS = {
    'cutoff_hz': 1.0,
    'order': 4,
    'phase': 'zero_phase_sosfiltfilt',
    'scope': 'each_contiguous_valid_span_within_each_cycle',
    'minimum_span_samples': 21,
    'output_columns': ['elbow_flexion_candidate_deg', 'wrist_flexion_proxy_deg',
                       'proximal_sagittal_tilt_deg'],
}
IMU_FIELDS = (
    'Time', 'Device name',
    'Angle X(°)', 'Angle Y(°)', 'Angle Z(°)',
    *(f'Quaternions {index}()' for index in range(4)),
)


@dataclass
class ImuStream:
    time: np.ndarray
    orientation: Rotation
    valid: np.ndarray
    diagnostics: dict


def read_emg(path):
    record = loadmat(path, squeeze_me=True)
    signal = record['data']
    if (signal.ndim != 2 or signal.shape[1] != 4 or len(signal) < 100
            or not np.isfinite(signal).all()
            or list(record['units']) != ['mV'] * 4
            or record['isi'] != 0.5 or record['isi_units'] != 'ms'
            or record['start_sample'] != 0):
        raise ValueError(f'Unexpected BIOPAC data, units or sample interval: {path}')
    return signal * 1000


def filter_emg(signal):
    band = butter(EMG_FILTER['bandpass_order'], EMG_FILTER['bandpass_hz'], btype='bandpass',
                  fs=EMG_FILTER['sample_rate_hz'], output='sos')
    return sosfiltfilt(band, signal, axis=0), envelope(signal, EMG_FILTER)


def host_seconds(text):
    hour, minute, second = text.strip().split(':')
    return int(hour) * 3600 + int(minute) * 60 + float(second)


def read_imu(path):
    rows = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        time_col, device_col, *values = [header.index(field) for field in IMU_FIELDS]
        for row in reader:
            rows.setdefault(row[device_col].strip(), []).append(
                (host_seconds(row[time_col]), *(float(row[col] or 'nan') for col in values))
            )
    if len(rows) != 2:
        raise ValueError(f'Expected two IMUs: {path}')
    epoch = min(values[0][0] for values in rows.values())
    return {device: reconstruct_stream(np.asarray(values), epoch)
            for device, values in rows.items()}


def reconstruct_stream(rows, epoch):
    host = rows[:, 0] - epoch
    if np.any(np.diff(host) < 0):
        raise ValueError('Nonmonotonic host time within IMU device')
    index = np.arange(len(host))
    # Median packet arrival times in one-second bins suppress Bluetooth burst jitter.
    starts = np.r_[0, np.flatnonzero(np.diff(host.astype(int))) + 1]
    stops = np.r_[starts[1:], len(host)]
    centers = (starts + stops - 1) / 2
    arrival = np.median(np.column_stack((host[centers.astype(int)],
                                        host[np.ceil(centers).astype(int)])), axis=1)
    step, intercept = np.polyfit(centers, arrival, 1)
    time = intercept + step * index
    residual = arrival - (intercept + step * centers)
    gaps = np.flatnonzero(np.diff(host) > 0.2)

    quat = rows[:, 4:8]
    norm = np.linalg.norm(quat, axis=1)
    candidate = np.flatnonzero(np.isfinite(quat).all(axis=1) & (np.abs(norm - 1) < 0.01))
    euler = Rotation.from_euler('xyz', rows[candidate, 1:4], degrees=True)
    rotations = Rotation.from_quat(quat[candidate][:, [1, 2, 3, 0]])
    # Euler output uses a software reference rotation and arrives in a different
    # Bluetooth field group. Compare after removing the fixed reference rotation.
    reference_offsets = rotations.inv() * euler
    reference = reference_offsets[::8].mean()
    agreement = (reference.inv() * reference_offsets).magnitude()
    good = candidate
    if len(good) < 100:
        raise ValueError('Insufficient finite near-unit quaternions')
    orientation = Slerp(time[good], rotations)(
        np.clip(time, time[good[0]], time[good[-1]])
    )
    valid = (index >= good[0]) & (index <= good[-1])
    for gap in np.flatnonzero(np.diff(good) * step > 0.15):
        valid[good[gap] + 1:good[gap + 1]] = False
    for gap in gaps:
        valid[np.abs(time - time[gap]) <= host[gap + 1] - host[gap]] = False
    return ImuStream(time, orientation, valid, {
        'rows': len(rows),
        'clock_seconds_per_row': float(step),
        'estimated_rows_per_second': float(1 / step),
        'host_anchor_residual_p95_seconds': float(np.quantile(np.abs(residual), 0.95)),
        'host_anchor_residual_max_seconds': float(np.max(np.abs(residual))),
        'host_arrival_gaps_over_200ms': int(len(gaps)),
        'quaternion_rejected_rows': int(len(rows) - len(good)),
        'quaternion_euler_reference_offset_deg': float(np.rad2deg(reference.magnitude())),
        'quaternion_euler_residual_p95_deg': float(np.rad2deg(np.quantile(agreement, 0.95))),
    })


def interpolate_imu(streams):
    fs = KINEMATICS_HZ
    first = int(np.ceil(max(stream.time[0] for stream in streams.values()) * fs))
    last = int(np.floor(min(stream.time[-1] for stream in streams.values()) * fs))
    time = np.arange(first, last + 1) / fs
    orientations, valid = {}, np.ones(len(time), dtype=bool)
    for device, stream in streams.items():
        orientations[device] = Slerp(stream.time, stream.orientation)(time)
        right = np.clip(np.searchsorted(stream.time, time), 1, len(stream.time) - 1)
        valid &= stream.valid[right] & stream.valid[right - 1]
    return time, orientations, valid


def lowpass_kinematics(values):
    sos = butter(2, 3, fs=KINEMATICS_HZ, output='sos')
    return sosfiltfilt(sos, values, axis=0)


def find_repetitions(tilt, time):
    """The acquisition protocol prescribes three consecutive blocks of five."""
    fs = KINEMATICS_HZ
    peaks, _ = find_peaks(tilt, prominence=0.65 * np.quantile(tilt, 0.9),
                         distance=16 * fs)
    completed, rejected = [], []
    for peak in peaks:
        threshold = max(10, 0.16 * tilt[peak])
        minimum = max(0, peak - 14 * fs)
        maximum = min(len(time), peak + 13 * fs)
        before = np.flatnonzero(tilt[minimum:peak] < threshold)
        after = np.flatnonzero(tilt[peak:maximum] < threshold)
        if not len(before) or not len(after):
            rejected.append({'peak_seconds': float(time[peak]), 'reason': 'no_return_to_baseline'})
            continue
        start, stop = minimum + before[-1], peak + after[0]
        duration = (stop - start) / fs
        if not 2.5 <= duration <= 14:
            rejected.append({'peak_seconds': float(time[peak]),
                             'threshold_excursion_seconds': duration,
                             'reason': 'excursion_outside_protocol_duration'})
            continue
        completed.append((start, peak, stop))
    if len(completed) != 15:
        raise ValueError(f'Expected 15 protocol repetitions, found {len(completed)}')
    peak_gaps = np.diff(time[np.asarray(completed)[:, 1]])
    if peak_gaps[[4, 9]].min() <= np.delete(peak_gaps, [4, 9]).max():
        raise ValueError('The longest breaks do not bound three blocks of five repetitions')
    return completed, rejected


def fit_tilt_axis(gravity, repetitions, valid):
    intervals = np.concatenate([np.arange(start, stop + 1)
                                for start, _, stop in repetitions])
    samples = gravity[intervals[valid[intervals]]]
    _, singular_values, axes = np.linalg.svd(samples - samples.mean(axis=0),
                                            full_matrices=False)
    axis = axes[-1]
    projected = gravity - (gravity @ axis)[:, None] * axis
    radii = np.linalg.norm(projected, axis=1)
    first = projected[repetitions[0][0] - KINEMATICS_HZ].copy()
    first /= np.linalg.norm(first)
    raw = np.unwrap(np.arctan2(np.cross(first, projected) @ axis, projected @ first))
    rises = [raw[peak] - np.median(raw[start - KINEMATICS_HZ:start])
             for start, peak, _ in repetitions]
    direction = np.sign(np.median(rises))
    if direction == 0:
        raise ValueError('Cannot establish the direction of flexion')
    return np.rad2deg(direction * raw), {
        'body_hinge_axis_flexion_positive': (direction * axis).tolist(),
        'gravity_plane_residual_fraction': float(singular_values[-1] ** 2
                                                 / np.sum(singular_values ** 2)),
        'gravity_projection_radius_p05': float(np.quantile(radii[intervals], 0.05)),
        'median_signed_flexion_excursion_deg': float(np.rad2deg(abs(np.median(rises)))),
    }


def filter_joint_angles(values, valid, lowpass):
    """Treat IMU clock gaps as segment boundaries before filtering or differentiating."""
    angle = np.full_like(values, np.nan)
    velocity = np.full_like(values[:, :2], np.nan)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for start, stop in edges.reshape(-1, 2):
        if stop - start < JOINT_ANGLE_LOWPASS['minimum_span_samples']:
            continue
        angle[start:stop] = sosfiltfilt(lowpass, values[start:stop], axis=0)
        velocity[start + 10:stop - 10] = savgol_filter(
            np.deg2rad(angle[start:stop, :2]), 21, 3, deriv=1,
            delta=1 / KINEMATICS_HZ, axis=0
        )[10:-10]
    return angle, velocity


def derive_kinematics(time, orientations, valid):
    fs = KINEMATICS_HZ
    joint_lowpass = butter(JOINT_ANGLE_LOWPASS['order'], JOINT_ANGLE_LOWPASS['cutoff_hz'],
                           fs=fs, output='sos')
    gravity = {device: lowpass_kinematics(rotation.inv().apply([0., 0., 1.]))
               for device, rotation in orientations.items()}
    tilt = {}
    for device, vectors in gravity.items():
        neutral = np.median(vectors[(time < 20) & valid], axis=0)
        cosine = (vectors @ neutral) / (np.linalg.norm(vectors, axis=1)
                                        * np.linalg.norm(neutral))
        tilt[device] = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
    wrist, proximal = sorted(tilt, key=lambda device: np.quantile(tilt[device], 0.9),
                             reverse=True)
    repetitions, rejected = find_repetitions(tilt[wrist], time)
    wrist_angle, wrist_qc = fit_tilt_axis(gravity[wrist], repetitions, valid)
    proximal_angle, proximal_qc = fit_tilt_axis(gravity[proximal], repetitions, valid)
    relative = orientations[proximal].inv() * orientations[wrist]
    # If gravity is nearly parallel to the fitted hinge, small attitude errors
    # can wrap the projected angle by a whole turn. Use 3D twist in that case.
    use_relative_twist = min(wrist_qc['gravity_projection_radius_p05'],
                             proximal_qc['gravity_projection_radius_p05']) < 0.2
    if use_relative_twist:
        wrist_angle, proximal_angle = tilt[wrist], tilt[proximal]
        relative_axes = np.array([
            (relative[peak] * relative[start - 2 * fs:start - fs // 2].mean().inv()).as_rotvec()
            for start, peak, _ in repetitions
        ])
        relative_axis = np.median(relative_axes, axis=0)
        relative_axis /= np.linalg.norm(relative_axis)
    elbow_candidate = np.full(len(time), np.nan)
    wrist_centered = elbow_candidate.copy()
    proximal_centered = elbow_candidate.copy()
    direct_relative = elbow_candidate.copy()
    velocity = elbow_candidate.copy()
    wrist_velocity = elbow_candidate.copy()
    cycle_id = np.zeros(len(time), dtype=np.int16)
    cycle_rows = []
    for number, (start, peak, stop) in enumerate(repetitions, 1):
        # Add same-cycle rest on both sides for a neutral reference and hold coverage.
        first, last = max(0, start - round(2 * fs)), min(len(time), stop + 2 * fs + 1)
        baseline = slice(first, start - fs // 2)
        region = slice(first, last)
        wrist_motion = wrist_angle[region] - np.median(wrist_angle[baseline])
        proximal_motion = proximal_angle[region] - np.median(proximal_angle[baseline])
        reference = relative[baseline].mean()
        delta = relative[region] * reference.inv()
        axis = delta[peak - first].as_rotvec()
        axis = relative_axis if use_relative_twist else axis / np.linalg.norm(axis)
        q = delta.as_quat()
        twist = np.unwrap(2 * np.arctan2(q[:, :3] @ axis, q[:, 3]))
        twist = np.rad2deg(twist - np.median(twist[:start - first - fs // 2]))
        direct_relative[region] = twist
        candidate = lowpass_kinematics(twist) if use_relative_twist else wrist_motion - proximal_motion
        angles, derivatives = filter_joint_angles(
            np.column_stack([candidate, wrist_motion, proximal_motion]), valid[region],
            joint_lowpass
        )
        elbow_candidate[region], wrist_centered[region], proximal_centered[region] = angles.T
        velocity[region], wrist_velocity[region] = derivatives.T
        cycle_id[region] = number

        top = int(np.argmax(wrist_motion))
        height = wrist_motion[top]
        crossing_10 = np.flatnonzero(wrist_motion[:top + 1] < 0.1 * height)
        crossing_90 = np.flatnonzero(wrist_motion[:top + 1] >= 0.9 * height)
        wrist_rise = (crossing_90[0] - crossing_10[crossing_10 < crossing_90[0]][-1]) / fs
        if not np.isfinite(angles[:, 0]).any():
            raise ValueError(f'Cycle {number} has no usable angle span after clock-gap filtering')
        rom = np.nanmax(angles, axis=0) - np.nanmin(angles, axis=0)
        ending = angles[-fs:, 0]
        ending = ending[np.isfinite(ending)]
        cycle_rows.append({
            'cycle': number,
            'protocol_speed': ('slow', 'normal', 'fast')[(number - 1) // 5],
            'cycle_start_seconds': float(time[first]),
            'movement_start_seconds': float(time[start]),
            'peak_seconds': float(time[first + top]),
            'movement_end_seconds': float(time[stop]),
            'cycle_stop_exclusive_seconds': float(time[last - 1] + 1 / fs),
            'wrist_tilt_rise_10_to_90_seconds': wrist_rise,
            'relative_angle_candidate_rom_deg': float(rom[0]),
            'wrist_tilt_rom_deg': float(rom[1]),
            'relative_angle_rom_before_1hz_deg': float(np.ptp(candidate)),
            'direct_relative_twist_rom_deg': float(np.ptp(twist)),
            'near_zero_end_candidate_deg': float(np.median(ending)) if len(ending) else None,
            'imu_clock_gap_in_cycle': bool(not valid[region].all()),
        })
    direct_relative[~valid] = np.nan
    diagnostics = {
        'wrist_device_inferred': wrist,
        'proximal_device_inferred': proximal,
        'wrist_axis': wrist_qc,
        'proximal_axis': proximal_qc,
        'elbow_angle_method': ('relative_quaternion_twist' if use_relative_twist
                               else 'gravity_projected_wrist_minus_proximal_tilt'),
        'wrist_proxy_method': ('gravity_vector_inclination' if use_relative_twist
                               else 'gravity_projected_tilt'),
        'device_inclination_p90_deg': {device: float(np.quantile(values, 0.9))
                                       for device, values in tilt.items()},
        'rejected_excursions': rejected,
    }
    return {
        'imu_time_s': time,
        'imu_clock_valid': valid,
        'cycle_id': cycle_id,
        'wrist_inclination_deg': tilt[wrist],
        'proximal_inclination_deg': tilt[proximal],
        'wrist_flexion_proxy_deg': wrist_centered,
        'wrist_flexion_proxy_velocity_rad_s': wrist_velocity,
        'proximal_sagittal_tilt_deg': proximal_centered,
        'elbow_flexion_candidate_deg': elbow_candidate,
        'elbow_flexion_candidate_velocity_rad_s': velocity,
        'relative_quaternion_twist_diagnostic_deg': direct_relative,
    }, cycle_rows, diagnostics


def estimate_alignment(kinematics, emg_envelope, cycles):
    """Estimate a diagnostic fixed lag from task activity, without a hardware trigger."""
    fs = 20
    step = KINEMATICS_HZ // fs
    time = kinematics['imu_time_s'][::step]
    tilt = kinematics['wrist_inclination_deg'][::step]
    emg = emg_envelope[::EMG_FILTER['sample_rate_hz'] // fs, 0]
    floor = max(float(np.quantile(emg, 0.30)), 1e-6)
    activity = np.log1p(np.maximum(emg, 0) / floor)
    activity = np.minimum(activity, np.quantile(activity, 0.99))
    lags = np.arange(-12 * fs, 12 * fs + 1) / fs
    windows = [(cycles[0]['cycle_start_seconds'] - 5,
                cycles[-1]['cycle_stop_exclusive_seconds'] + 5)]
    windows.extend((cycles[i]['cycle_start_seconds'] - 5,
                    cycles[i + 4]['cycle_stop_exclusive_seconds'] + 5)
                   for i in (0, 5, 10))
    estimates = []
    for first, last in windows:
        mask = ((time >= max(first, 12)) & (time <= last)
                & (time + 12 <= (len(activity) - 1) / fs))
        selected = time[mask]
        reference = tilt[mask]
        reference = (reference - reference.mean()) / reference.std()
        tested = np.interp((selected + lags[:, None]) * fs,
                           np.arange(len(activity)), activity)
        tested -= tested.mean(axis=1, keepdims=True)
        scores = np.mean(tested * reference, axis=1) / tested.std(axis=1)
        best = int(np.argmax(scores))
        alternative = float(scores[np.abs(lags - lags[best]) >= 1].max())
        estimates.append({
            'emg_minus_imu_lag_seconds': float(lags[best]),
            'pearson_r': float(scores[best]),
            'peak_margin_outside_1_second': float(scores[best] - alternative),
            'search_boundary': bool(best == 0 or best == len(lags) - 1),
        })
    overall, *blocks = estimates
    spread = float(np.ptp([block['emg_minus_imu_lag_seconds'] for block in blocks]))
    return {
        'status': 'diagnostic_only_unverified_no_common_trigger',
        'method': 'CH1 log-envelope vs wrist inclination, lag search +/-12 s at 20 Hz',
        'mapping': 'candidate_emg_time_s = imu_time_s + emg_minus_imu_lag_seconds',
        'overall': overall,
        'blocks': dict(zip(('slow', 'normal', 'fast'), blocks)),
        'block_lag_spread_seconds': spread,
    }


def write_kinematics(path, kinematics):
    columns = list(kinematics)
    table = np.column_stack([kinematics[column] for column in columns])
    formats = ['%d' if column in ('imu_clock_valid', 'cycle_id') else '%.8f'
               for column in columns]
    np.savetxt(path, table, delimiter=',', header=','.join(columns), comments='', fmt=formats)


def process_trial(dataset, destination, subject):
    number = int(subject[1:])
    source_dir = dataset / f'Subject {number}'
    emg_path = source_dir / f'{subject}_EMG_data' / f's{number}_EMG_0.0kg.mat'
    imu_path = source_dir / f'{subject}_IMU_data' / f's{number}_IMU_0.0kg.csv'
    sources = {kind: {'path': path.relative_to(dataset).as_posix(), 'sha256': sha256(path)}
               for kind, path in [('emg', emg_path), ('imu', imu_path)]}
    emg = read_emg(emg_path)
    bandpass, emg_envelope = filter_emg(emg)
    streams = read_imu(imu_path)
    kinematics, cycles, diagnostics = derive_kinematics(*interpolate_imu(streams))
    alignment = estimate_alignment(kinematics, emg_envelope, cycles)
    offset = alignment['overall']['emg_minus_imu_lag_seconds']
    emg_time = kinematics['imu_time_s'] + offset
    emg_rate = EMG_FILTER['sample_rate_hz']
    kinematics['emg_time_candidate_s'] = np.where(
        (emg_time >= 0) & (emg_time <= (len(emg) - 1) / emg_rate), emg_time, np.nan
    )
    for cycle in cycles:
        cycle['emg_start_candidate_seconds'] = cycle['cycle_start_seconds'] + offset
        cycle['emg_stop_candidate_seconds'] = cycle['cycle_stop_exclusive_seconds'] + offset
        cycle['alignment_status'] = alignment['status']

    trial = destination / subject
    trial.mkdir()
    np.savez_compressed(trial / 'emg_uv.npz',
                        sample_rate_hz=emg_rate, channels=CHANNELS,
                        time_s=np.arange(len(emg)) / emg_rate,
                        bandpass_uv=bandpass.astype(np.float32),
                        envelope_uv=emg_envelope.astype(np.float32))
    write_kinematics(trial / 'kinematics_100hz.csv', kinematics)
    with (trial / 'cycles.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cycles[0]))
        writer.writeheader()
        writer.writerows(cycles)
    files = {file.name: sha256(file) for file in sorted(trial.iterdir())}
    return {
        'sources': sources,
        'derived_sha256': files,
        'emg_samples': len(emg),
        'kinematics_samples': len(kinematics['imu_time_s']),
        'nominal_imu_hz': 900 if subject == 'S1' else 200,
        'devices': {device: stream.diagnostics for device, stream in streams.items()},
        'kinematics_qc': diagnostics,
        'alignment': alignment,
        'cycles': cycles,
    }
