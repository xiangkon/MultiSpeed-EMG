"""Construct tail-aligned input histories on the common frozen ULTra target grid."""
import hashlib
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from src.motion_decoding.features import extract_amplitude_features
from src.preprocessing.emg import sha256
from src.preprocessing.ultra_emg import read_emg
from .data import SPEEDS, load_features
from .evaluation import BINS, speed_bin

TRAINING_SPLITS = ('train', 'validation')


def array_hash(*arrays):
    result = hashlib.sha256()
    for array in arrays:
        a = np.ascontiguousarray(array)
        result.update(f'{a.dtype.str}:{a.shape}:'.encode())
        result.update(a.tobytes())
    return result.hexdigest()


def read_trial(data, subject, speed):
    scope = data['scope'][subject][speed]
    source = f"{subject}/Elbow Flexion/EMG/{scope['trial']}.csv"
    path = Path(data['data_root']) / source
    if sha256(path) != data['source_hashes'][source]:
        raise ValueError(f'Frozen EMG changed: {path}')
    config = data['config']
    fs, kinematic_rate = config['sample_rate_hz'], config['kinematic_rate_hz']
    clock, elapsed, emg = read_emg(path, {'samples_per_frame': fs//kinematic_rate, 'sample_rate_hz': fs})
    time = elapsed+(clock[0, 0]-1)/kinematic_rate+clock[0, 1]/fs
    record = scope['effective_range']
    rows = slice(record['emg_start_row']-1, record['emg_end_row'])
    return time[rows], emg[rows, :2], scope


def target_arrays(dataset_path, data, subject, speed, split, trial, lengths, sub_ms):
    """Read frozen target times and verify the right-exclusive EMG alignment."""
    if split not in TRAINING_SPLITS:
        raise ValueError('Window screening only constructs training and validation inputs')
    time, emg, scope = trial
    segment = scope['splits'][split]
    config = data['config']
    fs, kinematic_rate = config['sample_rate_hz'], config['kinematic_rate_hz']
    inside = (time >= segment['start_time']-1e-8) & (time < segment['stop_time_exclusive']-1e-8)
    time, emg = time[inside], emg[inside]
    if len(emg) != segment['emg_segment_samples']:
        raise ValueError(f'Segment differs from frozen split: {subject}/{speed}/{split}')
    sos = butter(config['bandpass_order'], config['bandpass_hz'], fs=fs, btype='bandpass', output='sos')
    signal = sosfiltfilt(sos, emg*1e6, axis=0)
    frozen = load_features(dataset_path, data, subject, speed, split)
    ends = np.searchsorted(time, frozen['time']-1e-8)
    if np.any(ends >= len(time)) or not np.allclose(time[ends], frozen['time'], rtol=0, atol=1e-8):
        raise ValueError(f'EMG right edge and target time differ: {subject}/{speed}/{split}')
    original_samples = round(config['window_ms']*fs/1000)
    original_start = ends-original_samples
    edge_samples = round(config['filter_edge_ms']*fs/1000)
    if np.any(original_start < edge_samples):
        raise ValueError('A frozen 200 ms window crosses the source filter margin')
    # The original whole-window features are an independent check on filtering and endpoints.
    np.testing.assert_allclose(extract_amplitude_features(signal, original_start, original_samples), frozen['x'],
                               rtol=1e-9, atol=1e-8)
    sub_samples = round(sub_ms*fs/1000)
    samples = {name: round(ms*fs/1000) for name, ms in lengths.items()}
    strides = {name: width//sub_samples for name, width in samples.items()}
    valid = {name: ends-width >= edge_samples for name, width in samples.items()}
    common = np.logical_and.reduce(list(valid.values()))
    if not common.any():
        raise ValueError(f'No common targets: {subject}/{speed}/{split}')
    longest = max(strides.values())
    end_ids = ends[common]
    sub_starts = end_ids[:, None] - np.arange(longest, 0, -1)[None, :]*sub_samples
    physical, inverse = np.unique(sub_starts, return_inverse=True)
    bank = extract_amplitude_features(signal, physical, sub_samples).reshape(-1, 3, 2)
    feature = bank[inverse.reshape(sub_starts.shape)].transpose(0, 2, 3, 1)
    for name, count in strides.items():
        direct_starts = end_ids[:, None] - np.arange(count, 0, -1)[None, :]*sub_samples
        # Recompute a few independent short windows to check the common right edge and feature order.
        check = np.unique([0, len(end_ids)//2, len(end_ids)-1])
        direct = extract_amplitude_features(signal, direct_starts[check].ravel(), sub_samples)
        direct = direct.reshape(len(check), count, 3, 2).transpose(0, 2, 3, 1)
        np.testing.assert_allclose(feature[check, :, :, -count:], direct, rtol=1e-9, atol=1e-9,
                                   err_msg=f'{subject}/{speed}/{split}/{name}')
    target_time = frozen['time'][common]
    ticks = np.rint(target_time*kinematic_rate).astype(np.int64)
    if len(np.unique(ticks)) != len(ticks) or not np.allclose(ticks/kinematic_rate, target_time, atol=1e-8, rtol=0):
        raise ValueError('Target IDs are not unique on the frozen IK grid')
    y = frozen['y'][common]
    bins = speed_bin(frozen['y'], data['speed_bins'][subject])
    rows = []
    for model, eligible in (*valid.items(), ('common', common)):
        for group, same in [('all', np.ones(len(bins), dtype=bool)),
                            *((label, bins == j) for j, label in enumerate(BINS))]:
            total, retained = int(same.sum()), int((same & eligible).sum())
            rows.append(dict(subject=subject, trial_speed=speed, trial_id=scope['trial'], split=split, model=model,
                             speed_group=group, frozen_targets=total, retained_targets=retained,
                             removed_insufficient_history=total-retained,
                             retention=retained/total if total else None))
    origins = np.flatnonzero(inside)[0]
    return dict(x=feature, y=y, time=target_time, tick=ticks, frozen_index=np.flatnonzero(common),
                speed_bin=bins[common], emg_end_index_in_effective_trial=origins+end_ids,
                cycle_in_split=np.searchsorted(segment['cycle_boundaries_seconds'], target_time+1e-8,
                                               side='right')-1,
                trial_id=np.array(scope['trial'])), bank, rows


def build_subject(dataset, data, subject, spec):
    parts, banks, coverage = {}, [], []
    for speed in SPEEDS:
        trial = read_trial(data, subject, speed)
        for split in TRAINING_SPLITS:
            values, bank, rows = target_arrays(dataset, data, subject, speed, split, trial, spec['window_ms'],
                                               spec['subwindow_ms'])
            parts[split, speed] = values
            coverage.extend(rows)
            if split == 'train':
                banks.append(bank)
    unique = np.concatenate(banks)
    mean, variance = unique.mean(axis=0), unique.var(axis=0)
    scale = np.where(variance > 1e-20, np.sqrt(variance), 1.)
    statistics = dict(mean=mean.ravel().tolist(), scale=scale.ravel().tolist(), physical_subwindows=len(unique),
                      training_scope='union_of_10ms_subwindows_used_by_common_W600_training_windows')
    # W200 has the original feature definition. A change in either support or normalization
    # defeats checkpoint reuse, even though validation predictions can be cropped later.
    by_speed = {s: parts['train', s]['x'][..., -20:] for s in SPEEDS}
    old_mean = np.mean([x.mean(axis=(0, 3)) for x in by_speed.values()], axis=0)
    old_var = np.mean([((x-old_mean[None, :, :, None])**2).mean(axis=(0, 3)) for x in by_speed.values()], axis=0)
    old_scale = np.where(old_var > 1e-20, np.sqrt(old_var), 1.)
    same_scaler = np.array_equal(mean.astype(np.float32), old_mean.astype(np.float32)) and np.array_equal(
        scale.astype(np.float32), old_scale.astype(np.float32))
    removed = {split: sum(r['removed_insufficient_history'] for r in coverage
                          if r['split'] == split and r['model'] == 'common' and r['speed_group'] == 'all')
               for split in TRAINING_SPLITS}
    return parts, statistics, coverage, dict(removed=removed, same_original_scaler_on_common_train=bool(same_scaler))
