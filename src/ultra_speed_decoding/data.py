"""Confirmed motion ranges, whole-cycle splits and split-local EMG features."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import numpy as np
from scipy.signal import butter, find_peaks, savgol_coeffs, savgol_filter, sosfiltfilt

from src.motion_decoding.features import extract_amplitude_features
from src.preprocessing.emg import sha256
from src.preprocessing.ultra_emg import read_emg
from src.preprocessing.ultra_motion_ranges import load_trial

ROOT = Path(__file__).resolve().parents[2]
SPEEDS = ('slow', 'normal', 'fast')
SUFFIXES = {'slow': 'Slow', 'normal': 'Normal', 'fast': 'Fast'}
SPLITS = ('train', 'validation', 'test')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def configured_path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def data_code_hashes():
    return {name: sha256(ROOT / name) for name in (
        'src/ultra_speed_decoding/data.py', 'src/motion_decoding/features.py',
        'src/preprocessing/emg.py', 'src/preprocessing/ultra_emg.py',
        'src/preprocessing/ultra_motion_ranges.py', 'src/visualization/ultra.py')}


def validate_data_config(config):
    expected = {'sample_rate_hz': 2000, 'kinematic_rate_hz': 100,
                'source_angle_unit': 'deg', 'target_unit': 'rad/s',
                'channels': ['IM EMG4', 'IM EMG5'], 'features': ['RMS', 'MAV', 'WL'],
                'window_ms': 200, 'stride_ms': 20, 'bandpass_hz': [20, 450],
                'bandpass_order': 4, 'filter_edge_ms': 200,
                'label_smoothing_frames': 21, 'label_polynomial_order': 3,
                'split_fractions': [0.6, 0.2, 0.2]}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f'Unsupported {key}; update implementation/method version explicitly')
    if config['minimum_complete_cycles'] < 5 or config['cycle_minimum_prominence_deg'] <= 0:
        raise ValueError('Invalid cycle protocol')
    if (config['cycle_minimum_distance_s'] <= 0 or config['near_stationary_minimum_rad_s'] <= 0
            or config['stationary_noise_multiplier'] <= 0):
        raise ValueError('Invalid cycle distance or stationary threshold')


def cycle_partition(time, angle, config):
    """Use smoothed angles for split discovery only, never for numerical labels."""
    smooth = savgol_filter(angle, config['label_smoothing_frames'], config['label_polynomial_order'])
    peaks, _ = find_peaks(-smooth, prominence=config['cycle_minimum_prominence_deg'],
                         distance=round(config['cycle_minimum_distance_s'] * config['kinematic_rate_hz']))
    count = len(peaks) - 1
    if count < config['minimum_complete_cycles']:
        raise ValueError(f'Only {count} complete cycles; need {config["minimum_complete_cycles"]}; review split protocol')
    targets = count*np.asarray(config['split_fractions'])
    allocated = np.floor(targets).astype(int)
    for index in np.argsort(-(targets-allocated), kind='stable')[:count-int(allocated.sum())]:
        allocated[index] += 1
    counts = allocated.tolist()
    boundaries = np.r_[0, np.cumsum(counts)]
    return {split: {'start_time': float(time[peaks[boundaries[i]]]),
                    'stop_time_exclusive': float(time[peaks[boundaries[i+1]]]),
                    'cycle_count': counts[i], 'total_complete_cycles': count,
                    'cycle_boundaries_seconds': time[peaks[boundaries[i]:boundaries[i+1]+1]].tolist()}
            for i, split in enumerate(SPLITS)}


def extract_segment(time, angle, emg_time, signal, segment, config):
    """All numerical filtering/derivatives operate inside one preassigned split."""
    start, stop = segment['start_time'], segment['stop_time_exclusive']
    ki = (time >= start - 1e-8) & (time < stop - 1e-8)
    ei = (emg_time >= start - 1e-8) & (emg_time < stop - 1e-8)
    kt, ka, et, raw = time[ki], np.deg2rad(angle[ki]), emg_time[ei], signal[ei]
    fs = config['sample_rate_hz']
    if len(kt) < config['label_smoothing_frames'] or len(raw) < fs:
        raise ValueError('Split is too short for filtering and windowing')
    filtered = sosfiltfilt(butter(config['bandpass_order'], config['bandpass_hz'],
                                 fs=fs, btype='bandpass', output='sos'), raw * 1e6, axis=0)
    velocity = savgol_filter(ka, config['label_smoothing_frames'], config['label_polynomial_order'],
                            deriv=1, delta=1/config['kinematic_rate_hz'])
    half = config['label_smoothing_frames'] // 2
    angle_residual = ka - savgol_filter(ka, config['label_smoothing_frames'], config['label_polynomial_order'])
    label_noise = np.gradient(angle_residual, kt)
    window = round(config['window_ms'] * fs / 1000)
    edge = config['filter_edge_ms'] / 1000
    # On the common 100 Hz clock, every other IK point is one 20 ms output.
    ticks = np.rint(kt * config['kinematic_rate_hz']).astype(np.int64)
    step = round(config['stride_ms'] * config['kinematic_rate_hz'] / 1000)
    candidate = np.flatnonzero((ticks % step == 0) & (kt >= et[0] + edge + window/fs - 1e-8)
                              & (kt <= et[-1] - edge + 1/fs + 1e-8))
    candidate = candidate[(candidate >= half) & (candidate < len(kt)-half)]
    ends = np.searchsorted(et, kt[candidate] - 1e-8)
    starts = ends - window
    if not len(starts) or np.any(starts < round(edge * fs)):
        raise ValueError('No complete split-local windows')
    if not np.allclose(et[starts], kt[candidate] - window/fs, atol=1e-8, rtol=0):
        raise ValueError('EMG/IK common clock mismatch')
    return {'x': extract_amplitude_features(filtered, starts, window),
            'y': velocity[candidate], 'time': kt[candidate],
            'label_noise': label_noise[candidate], 'angle_residual': angle_residual[candidate]}, {
                **segment, 'samples': len(candidate), 'first_prediction_time': float(kt[candidate[0]]),
                'last_prediction_time': float(kt[candidate[-1]]),
                'emg_segment_samples': len(raw), 'ik_segment_samples': len(kt)}


def thresholds(training, config):
    values = np.concatenate([np.abs(training[s]['y']) for s in SPEEDS])
    residual = np.concatenate([training[s]['angle_residual'] for s in SPEEDS])
    width, order = config['label_smoothing_frames'], config['label_polynomial_order']
    smooth_coeff = savgol_coeffs(width, order)
    derivative_coeff = savgol_coeffs(width, order, deriv=1, delta=1/config['kinematic_rate_hz'])
    residual_gain = np.sqrt(1 - 2*smooth_coeff[width//2] + np.sum(smooth_coeff**2))
    angle_noise = 1.4826*np.median(np.abs(residual-np.median(residual)))/residual_gain
    velocity_noise = float(angle_noise*np.linalg.norm(derivative_coeff))
    stationary = max(config['near_stationary_minimum_rad_s'], config['stationary_noise_multiplier']*velocity_noise)
    moving = values[values > stationary]
    if len(moving) < 30:
        raise ValueError('Too few nonstationary training targets')
    low, high = np.quantile(moving, [1/3, 2/3])
    if not stationary < low < high:
        raise ValueError('Degenerate speed bins')
    noise = float(np.sqrt(np.mean(np.concatenate([training[s]['label_noise'] for s in SPEEDS])**2)))
    return {'near_stationary_rad_s': stationary, 'low_upper_rad_s': float(low),
            'medium_upper_rad_s': float(high), 'fit_scope': 'all_three_training_segments_only',
            'label_velocity_noise_std_estimate_rad_s': velocity_noise,
            'noise_model': 'MAD angle high-frequency residual; independent-noise SG derivative gain approximation',
            'label_residual_derivative_rms_rad_s': noise,
            'noise_above_stationary_threshold': noise > stationary}


def inspect_dataset(config_path, subjects=None):
    config_path = Path(config_path).resolve()
    config = read_json(config_path)
    validate_data_config(config)
    root = configured_path(config['data_root'])
    source_config_path = root / 'dataset_config.json'
    source = read_json(source_config_path)
    section = source['effective_motion']
    if section['review_status'] != 'confirmed':
        raise ValueError('Effective motion configuration is not confirmed')
    available = sorted(set(section['subjects']) - set(source['excluded_subjects']))
    selected = available if subjects is None else list(subjects)
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(available):
        raise ValueError('Unknown, duplicate or excluded subjects requested')
    arrays, records, inputs, bins = {}, {}, {}, {}
    for subject in selected:
        records[subject] = {}
        train = {}
        for speed in SPEEDS:
            name = f'{subject}_ElbowFlexion_{SUFFIXES[speed]}'
            record = section['subjects'][subject]['trials'][name]
            if record['review_status'] != 'confirmed':
                raise ValueError(f'Unconfirmed range: {name}')
            for relative, expected in record['source_sha256'].items():
                path = (root / relative).resolve()
                if not path.is_relative_to(root) or sha256(path) != expected:
                    raise ValueError(f'Source hash mismatch: {relative}')
                inputs[relative] = expected
            trial = load_trial(root, subject, name)
            if set(record['source_sha256']) != {p.relative_to(root).as_posix() for p in trial['paths'].values()}:
                raise ValueError(f'Incomplete source hash inventory: {name}')
            clock, _, raw = read_emg(trial['paths']['raw_emg'], {'sample_rate_hz': 2000, 'samples_per_frame': 20})
            a, b = record['ik_start_row'] - 1, record['ik_end_row']
            ea, eb = record['emg_start_row'] - 1, record['emg_end_row']
            if (b > len(trial['time']) or eb > len(raw) or a < 0 or ea < 0 or a >= b or ea >= eb
                    or trial['frames'][a] != record['start_frame']
                    or trial['frames'][b-1] != record['end_frame']
                    or not np.isclose(trial['time'][a], record['start_time_seconds'], atol=1e-8, rtol=0)
                    or not np.isclose(trial['time'][b-1], record['end_time_seconds'], atol=1e-8, rtol=0)
                    or not np.isclose(trial['emg_time'][ea], record['start_time_seconds'], atol=1e-8, rtol=0)
                    or not np.isclose(trial['emg_time'][eb-1]+.0005, record['stop_time_exclusive_seconds'], atol=1e-8, rtol=0)
                    or clock[ea].tolist() != [record['emg_start_frame'], record['emg_start_subframe']]
                    or clock[eb-1].tolist() != [record['emg_end_frame'], record['emg_end_subframe']]):
                raise ValueError(f'Configured range/time/frame mismatch: {name}')
            time, angle = trial['time'][a:b], trial['angle'][a:b]
            partitions = cycle_partition(time, angle, config)
            records[subject][speed] = {'trial': name, 'effective_range': record, 'splits': {}}
            for split, segment in partitions.items():
                values, info = extract_segment(time, angle, trial['emg_time'][ea:eb], raw[ea:eb, :2], segment, config)
                arrays[(subject, speed, split)] = values
                records[subject][speed]['splits'][split] = info
                if split == 'train':
                    train[speed] = values
        bins[subject] = thresholds(train, config)
        print(f'{subject}: ' + ', '.join(f'{s} cycles={records[subject][s]["splits"]["train"]["total_complete_cycles"]} '
              + '/'.join(str(records[subject][s]['splits'][k]['samples']) for k in SPLITS) for s in SPEEDS), flush=True)
        print(f'  training-only |velocity| bin edges (rad/s): '
              f'{bins[subject]["near_stationary_rad_s"]:.3f}, {bins[subject]["low_upper_rad_s"]:.3f}, '
              f'{bins[subject]["medium_upper_rad_s"]:.3f}; '
              f'label-noise SD estimate={bins[subject]["label_velocity_noise_std_estimate_rad_s"]:.3f}', flush=True)
    provenance = {'config': config, 'source_dataset_config_sha256': sha256(source_config_path),
                  'source_hashes': inputs, 'code_sha256': data_code_hashes(), 'subjects': selected}
    manifest = {'schema': 1, 'fingerprint': digest(provenance), **provenance,
                'dataset_config_path': str(source_config_path), 'data_root': str(root),
                'excluded_subjects': source['excluded_subjects'], 'scope': records, 'speed_bins': bins,
                'units': {'raw': 'V', 'filtered': 'uV', 'source_angle': 'deg',
                          'angle_residual': 'rad', 'velocity': 'rad/s', 'time': 's'},
                'feature_order': ['RMS_biceps', 'RMS_triceps', 'MAV_biceps', 'MAV_triceps', 'WL_biceps', 'WL_triceps']}
    return arrays, manifest


def verify_dataset(path, check_files=False):
    path = Path(path).resolve()
    manifest = read_json(path)
    if manifest.get('status') != 'complete' or manifest.get('schema') != 1:
        raise ValueError('Dataset is incomplete or unsupported')
    if manifest.get('units', {}).get('velocity') != 'rad/s' or manifest.get('config', {}).get('target_unit') != 'rad/s':
        raise ValueError('Expected a rad/s dataset; prepare the new unit version instead of reusing degree data')
    if manifest['code_sha256'] != data_code_hashes():
        raise ValueError('Data implementation changed; prepare a new dataset')
    if check_files:
        for relative, expected in manifest['files'].items():
            file = (path.parent / relative).resolve()
            if not file.is_relative_to(path.parent) or sha256(file) != expected:
                raise ValueError(f'Dataset file changed: {relative}')
    return manifest


def prepare_dataset(config_path, subjects=None, check_only=False):
    arrays, manifest = inspect_dataset(config_path, subjects)
    if check_only:
        print('Read-only check complete; no training or output writes.', flush=True)
        return None
    config = manifest['config']
    directory = configured_path(config['output_root']) / config['method_version'] / manifest['fingerprint']
    if directory.exists():
        existing = verify_dataset(directory / 'manifest.json', check_files=True)
        if existing['fingerprint'] != manifest['fingerprint']:
            raise ValueError('Existing dataset fingerprint conflict')
        return directory / 'manifest.json'
    directory.mkdir(parents=True, exist_ok=False)
    try:
        manifest['files'] = {}
        for (subject, speed, split), values in arrays.items():
            relative = f'{subject}/{speed}/{split}.npz'
            path = directory / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **values)
            manifest['files'][relative] = sha256(path)
        manifest.update(status='complete', created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), timezone='Asia/Shanghai')
        write_json(directory / 'manifest.json', manifest)
    except BaseException:
        shutil.rmtree(directory)
        raise
    return directory / 'manifest.json'


def load_features(manifest_path, manifest, subject, speed, split):
    relative = f'{subject}/{speed}/{split}.npz'
    path = Path(manifest_path).resolve().parent / relative
    if sha256(path) != manifest['files'][relative]:
        raise ValueError(f'Feature hash mismatch: {relative}')
    with np.load(path, allow_pickle=False) as archive:
        values = {key: archive[key] for key in ('x', 'y', 'time')}
    if (values['x'].shape != (len(values['y']), 6) or values['time'].shape != values['y'].shape
            or not all(np.isfinite(v).all() for v in values.values())):
        raise ValueError(f'Invalid feature arrays: {relative}')
    return values
