"""Export split-local filtered elbow angles on the frozen ULTra clock."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import numpy as np
from scipy.signal import butter, savgol_filter, sosfiltfilt

from src.preprocessing.emg import sha256
from src.visualization.ultra import COORDINATES, read_ik
from .data import SPEEDS, SPLITS, configured_path, load_features, read_json, write_json

ANGLE_COLUMN = 'elbow_flex_r_deg'


def angle_path(data, subject, speed, cutoff_hz):
    trial = data['scope'][subject][speed]['trial']
    return Path(subject) / f'{trial}_lowpass{cutoff_hz:g}hz.csv'


def differentiate(angle_deg, config):
    return savgol_filter(np.deg2rad(angle_deg), config['label_smoothing_frames'],
                         config['label_polynomial_order'], deriv=1, delta=1/config['kinematic_rate_hz'])


def export_angles(spec, dataset_path, data):
    root = configured_path(spec['angle_output_root'])
    manifest_path = root/'manifest.json'
    cutoff_hz = spec['filter']['cutoff_hz']
    identity = dict(schema=1, filter=spec['filter'], dataset_fingerprint=data['fingerprint'],
                    dataset_manifest_sha256=sha256(dataset_path), angle_unit='deg')
    inventory = {angle_path(data, subject, speed, cutoff_hz).as_posix()
                 for subject in data['subjects'] for speed in SPEEDS}
    if root.exists():
        manifest = read_json(manifest_path)
        if (any(manifest.get(k) != v for k, v in identity.items())
                or manifest.get('status') != 'complete' or set(manifest['files']) != inventory
                or any(sha256(root/name) != digest for name, digest in manifest['files'].items())):
            raise ValueError(f'Filtered angle export differs from its frozen specification: {root}')
        return manifest_path, manifest

    protocol = data['config']
    source_root = Path(data['data_root'])
    fs = protocol['kinematic_rate_hz']
    sos = butter(spec['filter']['order'], cutoff_hz, fs=fs, output='sos')
    elbow = COORDINATES.index('elbow_flex_r')
    with TemporaryDirectory(prefix='ultra_lowpass_angles_') as tmp:
        staging = Path(tmp)/'angles'
        files = {}
        for subject in data['subjects']:
            for speed in SPEEDS:
                scope = data['scope'][subject][speed]
                trial = scope['trial']
                base = source_root/subject/'Elbow Flexion'
                sources = (base/'Processed IK'/f'{trial}.csv', base/'Raw IK'/f'{trial}.mot')
                for path in sources:
                    if sha256(path) != data['source_hashes'][path.relative_to(source_root).as_posix()]:
                        raise ValueError(f'Original IK source changed: {path}')
                time, radians, _ = read_ik(*sources)
                degrees = np.rad2deg(radians[:, elbow])
                relative = angle_path(data, subject, speed, cutoff_hz)
                destination = staging/relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open('w', encoding='utf-8', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(('split', 'time_s', ANGLE_COLUMN))
                    for split in SPLITS:
                        part = scope['splits'][split]
                        mask = (time >= part['start_time']-1e-8) & (time < part['stop_time_exclusive']-1e-8)
                        clock, raw = time[mask], degrees[mask]
                        if len(clock) != part['ik_segment_samples']:
                            raise ValueError(f'IK split length mismatch: {subject}/{speed}/{split}')
                        original = load_features(dataset_path, data, subject, speed, split)
                        indices = aligned_indices(clock, original['time'])
                        np.testing.assert_allclose(differentiate(raw, protocol)[indices], original['y'],
                                                   rtol=1e-10, atol=1e-9)
                        filtered = sosfiltfilt(sos, raw)
                        writer.writerows(zip([split]*len(clock), clock, filtered))
                files[relative.as_posix()] = sha256(destination)
        root.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(staging, root)
    manifest = dict(**identity, producer_sha256=sha256(Path(__file__)), status='complete', files=files)
    write_json(manifest_path, manifest)
    return manifest_path, manifest


def aligned_indices(clock, window_times):
    positions = np.searchsorted(clock, window_times-1e-8)
    if np.any(positions >= len(clock)) or not np.allclose(clock[positions], window_times, rtol=0, atol=1e-8):
        raise ValueError('Filtered angle samples do not align to the frozen window endpoints')
    return positions


def read_angles(angle_root, angle_manifest, data, subject, speed):
    relative = angle_path(data, subject, speed, angle_manifest['filter']['cutoff_hz'])
    path = angle_root/relative
    if sha256(path) != angle_manifest['files'][relative.as_posix()]:
        raise ValueError(f'Filtered angle file changed: {path}')
    angles = np.genfromtxt(path, delimiter=',', names=True, dtype=('U10', 'f8', 'f8'), encoding='utf-8')
    return {split: angles[angles['split'] == split] for split in SPLITS}


def filtered_velocity(angles, window_times, data, subject, speed, split):
    clock = angles['time_s']
    config = data['config']
    part = data['scope'][subject][speed]['splits'][split]
    if (len(clock) != part['ik_segment_samples']
            or not np.allclose(np.diff(clock), 1/config['kinematic_rate_hz'], rtol=0, atol=1e-8)
            or not np.isclose(clock[0], part['start_time'], rtol=0, atol=1e-8)
            or not np.isfinite(angles[ANGLE_COLUMN]).all()):
        raise ValueError(f'Invalid filtered angle split: {subject}/{speed}/{split}')
    return differentiate(angles[ANGLE_COLUMN], config)[aligned_indices(clock, window_times)]
