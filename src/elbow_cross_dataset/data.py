"""Freeze repeat-grouped Elbow-EMG-IMU folds and fold-local decoding inputs."""

import csv
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.signal import butter, sosfiltfilt

from ..motion_decoding.features import extract_amplitude_features
from ..preprocessing.elbow_emg_imu import EMG_FILTER, read_emg
from ..preprocessing.emg import envelope, sha256

ROOT = Path(__file__).resolve().parents[2]
SPEEDS = ('slow', 'normal', 'fast')
SPLITS = ('train', 'validation', 'test')
VELOCITY = 'elbow_flexion_candidate_velocity_rad_s'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def run_path(root, prefix):
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')
    path = root / f'{prefix}_{stamp}'
    path.mkdir(parents=True, exist_ok=False)
    return path


def load_repetitions(index_path, source_manifest, subject, provisional):
    with index_path.open(encoding='utf-8-sig', newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['subject'] == subject and r['load'] == '0.0kg']
    records = {int(r['cycle']): r for r in source_manifest['trials'][subject]['cycles']}
    if len(rows) != len(records) or len({int(r['cycle']) for r in rows}) != len(rows):
        raise ValueError(f'{subject}: repeat index does not match the source manifest')
    result = []
    counts = defaultdict(int)
    for row in sorted(rows, key=lambda r: float(r['cycle_start_seconds'])):
        cycle = int(row['cycle'])
        record = records.get(cycle, {})
        speed = row['protocol_speed']
        start, stop = (float(row[k]) for k in ('cycle_start_seconds', 'cycle_stop_exclusive_seconds'))
        first, last = (float(row[k]) for k in ('flexion_start_s', 'flexion_end_s'))
        if (record.get('protocol_speed') != speed or speed not in SPEEDS
                or not np.isclose(start, record['cycle_start_seconds'], rtol=0, atol=1e-7)
                or not np.isclose(stop, record['cycle_stop_exclusive_seconds'], rtol=0, atol=1e-7)
                or not start <= first < last <= stop):
            raise ValueError(f'{subject}: inconsistent speed or boundaries for cycle {cycle}')
        if not provisional and row.get('phase_status') != 'verified_active_flexion':
            raise ValueError(f'{subject}: active flexion boundaries are still provisional')
        counts[speed] += 1
        result.append({'cycle': cycle, 'speed': speed, 'repetition': counts[speed],
                       'cycle_start_s': start, 'cycle_stop_s': stop,
                       'flexion_start_s': first, 'flexion_stop_s': last})
    if dict(counts) != dict.fromkeys(SPEEDS, 5):
        raise ValueError(f'{subject}: five usable repeats per speed are required')
    return result


def assign_fold(repetitions, config, fold):
    mapping = {number: role for role in SPLITS for number in np.atleast_1d(config[role])}
    if (set(mapping) != set(range(1, 6))
            or any(list(mapping.values()).count(role) != count
                   for role, count in zip(SPLITS, (3, 1, 1)))):
        raise ValueError(f'Fold {fold}: expected three train, one validation, one test repeat')
    return [dict(row, split=mapping[row['repetition']], fold=fold) for row in repetitions]


def diagnostic_offset(motion, raw_biceps, repeats, settings, emg_hz):
    """Score offsets inside disjoint nominal recording cells owned by training repeats."""
    hz = settings['sample_hz']
    radius = settings['search_seconds']
    offsets = np.arange(-radius * hz, radius * hz + 1) / hz
    native_time = np.arange(len(raw_biceps)) / emg_hz
    t = motion['imu_time_s'][::100 // hz]
    tilt = motion['wrist_inclination_deg'][::100 // hz]
    boundaries = [native_time[0], *((a['cycle_stop_s'] + b['cycle_start_s']) / 2
                  for a, b in zip(repeats[:-1], repeats[1:])), native_time[-1]]
    correlations = []
    for index, repeat in enumerate(repeats):
        if repeat['split'] != 'train':
            continue
        left, right = boundaries[index:index + 2]
        # Every tested lag must stay within this repeat's nominal EMG cell.
        mask = ((t >= max(left + radius + 1/emg_hz, repeat['cycle_start_s']))
                & (t < min(right - radius - 1/emg_hz, repeat['cycle_stop_s'])))
        y = tilt[mask]
        if len(y) < hz or np.std(y) == 0:
            continue
        a, b = np.searchsorted(native_time, [left, right])
        activity = envelope(raw_biceps[a:b], EMG_FILTER)
        floor = max(np.quantile(activity, .30), 1e-6)
        activity = np.log1p(np.maximum(activity, 0) / floor)
        x = np.interp(t[mask] + offsets[:, None], native_time[a:b], activity)
        x -= x.mean(axis=1, keepdims=True)
        centered = y - y.mean()
        denominator = np.linalg.norm(x, axis=1) * np.linalg.norm(centered)
        if np.all(denominator > 0):
            correlations.append((x @ centered) / denominator)
    if len(correlations) < 3:
        raise ValueError('Fewer than three training repeats have enough usable sync data')
    scores = np.mean(correlations, axis=0)
    best = int(np.argmax(scores))
    return {'offset_s': float(offsets[best]), 'mean_activity_correlation': float(scores[best]),
            'training_repeats_used': len(correlations),
            'search_boundary': best in (0, len(scores) - 1),
            'scope': 'training_repeats_only_diagnostic_not_physical_calibration'}


def extract_repeat(motion, raw, repeat, offset, config, *, waveform=False):
    fs, hz = config['emg_hz'], config['imu_hz']
    window = config['window_ms'] * fs // 1000
    edge = config['filter_edge_ms'] * fs // 1000
    stride = config['stride_ms'] * hz // 1000
    steps = config['subwindows']
    time, velocity = motion['imu_time_s'], motion[VELOCITY]
    within = ((time >= repeat['flexion_start_s'] - 1e-8)
              & (time < repeat['flexion_stop_s'] - 1e-8)
              & (motion['cycle_id'] == repeat['cycle'])
              & (motion['imu_clock_valid'] == 1) & np.isfinite(velocity))
    runs = np.flatnonzero(np.diff(np.r_[False, within, False])).reshape(-1, 2)
    sos = butter(config['bandpass_order'], config['bandpass_hz'], fs=fs, btype='bandpass', output='sos')
    parts = []
    for first, stop in runs:
        left, right = np.ceil((np.array([time[first], time[stop - 1] + 1/hz])
                               + offset) * fs - 1e-8).astype(int)
        left, right = max(left, 0), min(right, len(raw))
        ticks = np.rint(time[first:stop] * hz).astype(np.int64)
        tick_index = (np.flatnonzero(ticks % stride == 0) + first)
        ends = np.ceil((time[tick_index] + offset) * fs - 1e-8).astype(int)
        usable = (ends - window >= left + edge) & (ends <= right - edge)
        ticks_kept, ends = tick_index[usable], ends[usable]
        if not len(ends):
            continue
        filtered = sosfiltfilt(sos, raw[left:right], axis=0)
        starts = ends - window - left
        x = extract_amplitude_features(filtered, starts, window)
        subwindow = window // steps
        substarts = (starts[:, None] + np.arange(steps) * subwindow).ravel()
        sliced = extract_amplitude_features(filtered, substarts, subwindow)
        sequence = sliced.reshape(-1, steps, 3, 2).transpose(0, 2, 3, 1)
        part = {'x': x, 'sequence': sequence, 'y': velocity[ticks_kept],
                      'time': time[ticks_kept], 'imu_index': ticks_kept,
                      'emg_start': ends - window, 'emg_stop': ends,
                      'cycle': np.full(len(ends), repeat['cycle']),
                      'repetition': np.full(len(ends), repeat['repetition'])}
        if waveform:
            samples = np.lib.stride_tricks.sliding_window_view(filtered, window, axis=0)
            part['waveform'] = samples[starts].reshape(-1, 2, steps, subwindow).transpose(0, 3, 1, 2).astype(np.float32)
        parts.append(part)
    if not parts:
        raise ValueError(f"No valid windows in cycle {repeat['cycle']} at offset {offset:.3f} s")
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}


def h2_thresholds(motion, training, train_repeats, config):
    time, velocity = motion['imu_time_s'], motion[VELOCITY]
    margin = config['stationary_core_margin_seconds']
    static = []
    for repeat in train_repeats:
        mask = ((time >= repeat['cycle_start_s'] + margin)
                & (time <= repeat['flexion_start_s'] - margin)
                & (motion['cycle_id'] == repeat['cycle']) & np.isfinite(velocity))
        values = velocity[mask]
        if len(values):
            static.append(values)
    if not static:
        raise ValueError('No pre-flexion samples to estimate training-fold stationary noise')
    static = np.concatenate(static)
    noise = float(1.4826 * np.median(np.abs(static - np.median(static))))
    threshold = max(config['stationary_minimum_rad_s'], config['stationary_mad_multiplier'] * noise)
    speed = np.abs(np.concatenate([part['y'] for part in training.values()]))
    moving = speed[speed > threshold]
    if len(moving) < 30:
        raise ValueError('Too few moving training windows for H2 thresholds')
    lower, upper = np.quantile(moving, config['moving_quantiles'])
    if not threshold < lower < upper:
        raise ValueError('Degenerate speed bins in training fold')
    return {'near_stationary_rad_s': threshold, 'low_upper_rad_s': float(lower),
            'medium_upper_rad_s': float(upper), 'static_samples': len(static),
            'static_mad_rad_s': noise, 'scope': 'training_repeats_only'}


def feature_scaler(training, speeds, key):
    axes = (0, 3) if key == 'sequence' else 0
    values = [training[s][key] for s in speeds]
    mean = np.mean([a.mean(axis=axes) for a in values], axis=0)
    variance = np.mean([((a - mean[..., None] if key == 'sequence' else a - mean)**2)
                        .mean(axis=axes) for a in values], axis=0)
    scale = np.sqrt(np.maximum(variance, 0))
    scale = np.where(scale > np.finfo(float).eps * np.maximum(1., np.abs(mean)), scale, 1.)
    return {'mean': mean.tolist(), 'scale': scale.tolist(), 'scope': 'training_equal_speed_weight'}


def ols_scalers(training, speeds):
    from .motion_decoding.models import fit_scaler
    x = np.concatenate([training[s]['x'] for s in speeds])
    y = np.concatenate([training[s]['y'] for s in speeds])[:, None]
    xm, xs, _ = fit_scaler(x)
    ym, ys, _ = fit_scaler(y)
    return {'x_mean': xm.tolist(), 'x_scale': xs.tolist(),
            'y_mean': ym.tolist(), 'y_scale': ys.tolist(),
            'scope': 'training_only_ols_preconditioning'}


def prepare(config_path, output=None, processed=None, repeat_index=None, *, waveform=False):
    cfg = read_json(config_path)
    dataset = ROOT / cfg['dataset_root']
    version = Path(processed or ROOT / cfg['processed']).resolve(strict=True)
    index = Path(repeat_index or ROOT / cfg['repetition_index']).resolve(strict=True)
    source_path = version / 'manifest.json'
    source = read_json(source_path)
    if cfg['load'] != '0.0kg' or source['nominal_load_condition'] != cfg['load']:
        raise ValueError('Only the fixed 0.0kg primary protocol is supported')
    if [fold['test'] for fold in cfg['folds']] != list(range(1, 6)):
        raise ValueError('Each repetition number must be held out for test exactly once')
    provisional = source.get('analysis_ready') is not True
    manifest = {'schema': 1, 'analysis_ready': not provisional,
                'status': 'provisional_sync_and_label_qc' if provisional else 'verified',
                'target_unit': 'rad/s', 'config': cfg, 'phase': cfg['phase'],
                'phase_scope': 'candidate_10_90_wrist_core' if provisional else 'verified_active_flexion',
                'source_manifest': str(source_path), 'source_manifest_sha256': sha256(source_path),
                'repetition_index': str(index), 'repetition_index_sha256': sha256(index),
                'config_sha256': sha256(config_path), 'code_sha256': sha256(__file__), 'subjects': {}}
    artifacts, window_rows = {}, []
    for subject in cfg['subjects']:
        source_trial = source['trials'][subject]
        raw_path = dataset / source_trial['sources']['emg']['path']
        motion_path = version / subject / 'kinematics_100hz.csv'
        if (sha256(raw_path) != source_trial['sources']['emg']['sha256']
                or sha256(motion_path) != source_trial['derived_sha256'][motion_path.name]):
            raise ValueError(f'{subject}: input hash mismatch')
        motion = np.genfromtxt(motion_path, delimiter=',', names=True)
        raw = read_emg(raw_path)[:, np.asarray(cfg['channels_1_based']) - 1]
        repetitions = load_repetitions(index, source, subject, provisional)
        verified_alignment = source_trial['alignment']
        if not provisional and not verified_alignment.get('independent_evidence'):
            raise ValueError(f'{subject}: verified preparation requires independent timing evidence')
        manifest['subjects'][subject] = {}
        for fold, assignment in enumerate(cfg['folds'], 1):
            splits = assign_fold(repetitions, assignment, fold)
            alignment = (diagnostic_offset(motion, raw[:, 0], splits, cfg['diagnostic_sync'],
                                           cfg['features']['emg_hz']) if provisional else
                         {'offset_s': float(verified_alignment['overall']['emg_minus_imu_lag_seconds']),
                          'scope': 'independent_sync_evidence'})
            data = {role: defaultdict(list) for role in SPLITS}
            for repeat in splits:
                values = extract_repeat(motion, raw, repeat, alignment['offset_s'], cfg['features'], waveform=waveform)
                repeat['windows'] = len(values['y'])
                data[repeat['split']][repeat['speed']].append(values)
            grouped = {role: {s: {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
                              for s, rows in data[role].items()} for role in SPLITS}
            train = grouped['train']
            thresholds = h2_thresholds(motion, train, [r for r in splits if r['split'] == 'train'], cfg['h2'])
            edges = [thresholds[k] for k in ('near_stationary_rad_s', 'low_upper_rad_s', 'medium_upper_rad_s')]
            files = {}
            for role, groups in grouped.items():
                for speed, values in groups.items():
                    labels = np.searchsorted(edges, np.abs(values['y']), side='left')
                    values['speed_bin'] = labels.astype(np.int8)
                    for i in range(len(labels)):
                        window_rows.append((subject, fold, role, speed, int(values['cycle'][i]),
                                            int(values['repetition'][i]), float(values['time'][i]),
                                            int(values['imu_index'][i]), int(values['emg_start'][i]),
                                            int(values['emg_stop'][i]), int(labels[i])))
                relative = f'{subject}/fold_{fold}/{role}.npz'
                artifacts[relative] = {f'{s}_{k}': v for s, values in groups.items()
                                       for k, v in values.items()}
                files[role] = relative
            manifest['subjects'][subject][str(fold)] = {
                'alignment': alignment, 'repetitions': splits, 'h2_thresholds': thresholds,
                'preprocessing_scalers': {
                    condition: {'mlp': feature_scaler(train, speeds, 'x'),
                                'cnn_lstm': feature_scaler(train, speeds, 'sequence'),
                                'ols': ols_scalers(train, speeds)}
                    for condition, speeds in cfg['conditions'].items()
                },
                'files': files}
        print(f'{subject}: frozen 5 folds', flush=True)
    output = run_path(ROOT / cfg['prepared_root'], 'folds') if output is None else Path(output)
    if not output.is_dir():
        output.mkdir(parents=True, exist_ok=False)
    elif output.is_dir() and any(output.iterdir()):
        raise FileExistsError(f'Nonempty output directory: {output}')
    for relative, arrays in artifacts.items():
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            np.savez_compressed(stream, **arrays)
    with (output / 'window_index.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('subject', 'fold', 'split', 'protocol_speed', 'cycle', 'repetition',
                         'imu_time_s', 'imu_row_index_0based', 'emg_start_index_0based',
                         'emg_stop_exclusive_index_0based', 'speed_bin'))
        writer.writerows(window_rows)
    manifest['artifact_sha256'] = {p: sha256(output / p) for p in (*artifacts, 'window_index.csv')}
    write_json(output / 'manifest.json', manifest)
    return output / 'manifest.json'
