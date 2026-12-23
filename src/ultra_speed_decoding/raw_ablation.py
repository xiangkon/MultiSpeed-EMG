"""Waveform inputs aligned to the frozen ULTra CNN-LSTM baseline."""
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from src.motion_decoding.features import extract_amplitude_features
from src.preprocessing.emg import sha256
from src.preprocessing.ultra_emg import read_emg
from . import matches_sources
from .cohort import LEGACY_SUBJECTS, SUBJECTS
from .additional_models import code_hashes, validate_config
from .data import SPEEDS, configured_path, load_features, read_json, verify_dataset


def baseline_context(baseline_path):
    baseline = read_json(baseline_path)
    dataset_path = Path(baseline['dataset_manifest'])
    if (baseline['status'] != 'evaluated' or baseline['pilot'] or baseline['spec']['model'] != 'cnn_lstm'
            or sha256(dataset_path) != baseline['dataset_manifest_sha256']):
        raise ValueError('Expected evaluated CNN-LSTM and its original dataset manifest')
    data = verify_dataset(dataset_path, check_files=True)
    if (data['fingerprint'] != baseline['dataset_fingerprint']
            or data['subjects'] != baseline['spec']['subjects']
            or data['subjects'] not in (LEGACY_SUBJECTS, SUBJECTS)):
        raise ValueError('Unexpected frozen ULTra study scope')
    conditions = (*SPEEDS, 'mixed')
    configs = {}
    for condition in conditions:
        frozen = baseline['training_configs'][condition]
        source = Path(frozen['path'])
        config = read_json(source)
        validate_config(config)
        if (sha256(source) != frozen['sha256'] or config != frozen['config']
                or config['condition'] != condition or config['model'] != 'cnn_lstm'
                or config['training']['seeds'] != list(range(5))
                or data['config'] != read_json(configured_path(config['dataset_config']))):
            raise ValueError(f'Baseline config mismatch: {condition}')
        configs[condition] = config
    if not matches_sources(baseline['code_sha256'], code_hashes()):
        raise ValueError('Unexpected CNN-LSTM baseline implementation')
    for subject in data['subjects']:
        for condition in conditions:
            job = baseline['jobs'][f'{subject}/{condition}']
            run = Path(job['run'])
            meta = read_json(run/'manifest.json')
            if (meta['status'] != 'evaluated' or meta['config'] != configs[condition]
                    or meta['dataset_fingerprint'] != data['fingerprint']
                    or meta['code_sha256'] != baseline['code_sha256']
                    or meta['completed_seeds'] != list(range(5))
                    or sha256(run/'model.pt') != job['model_sha256']
                    or sha256(run/'test_predictions.csv') != meta['evaluation_files']['test_predictions.csv']):
                raise ValueError(f'Frozen TD job mismatch: {subject}/{condition}')
    return dataset_path, data, configs


def block_waveform(windows, steps=20):
    """Return [window, sample within block, muscle, block]."""
    return windows.reshape(len(windows), steps, -1, 2).transpose(0, 2, 3, 1)


def load_trial_inputs(dataset_path, dataset, subject, speed, splits):
    """Filter each split separately and check every window against its frozen features."""
    scope = dataset['scope'][subject][speed]
    source = f"{subject}/Elbow Flexion/EMG/{scope['trial']}.csv"
    path = Path(dataset['data_root']) / source
    if sha256(path) != dataset['source_hashes'][source]:
        raise ValueError(f'Raw source changed: {path}')
    ds = dataset['config']
    fs, ik = ds['sample_rate_hz'], ds['kinematic_rate_hz']
    clock, elapsed, emg = read_emg(path, {'samples_per_frame': fs//ik, 'sample_rate_hz': fs})
    time = elapsed + (clock[0, 0]-1)/ik + clock[0, 1]/fs
    record = scope['effective_range']
    section = slice(record['emg_start_row']-1, record['emg_end_row'])
    time, emg = time[section], emg[section, :2]
    sos = butter(ds['bandpass_order'], ds['bandpass_hz'], fs=fs, btype='bandpass', output='sos')
    window = round(ds['window_ms']*fs/1000)
    offsets = np.arange(window)
    result = {}
    for split in splits:
        trial = load_features(dataset_path, dataset, subject, speed, split)
        segment = scope['splits'][split]
        inside = (time >= segment['start_time']-1e-8) & (time < segment['stop_time_exclusive']-1e-8)
        local_time = time[inside]
        ends = np.searchsorted(local_time, trial['time']-1e-8)
        starts = ends-window
        if (len(local_time) != segment['emg_segment_samples']
                or np.any(starts < 0) or np.any(ends >= len(local_time))
                or not np.allclose(local_time[ends], trial['time'], rtol=0, atol=1e-8)):
            raise ValueError(f'Window alignment mismatch: {subject}/{speed}/{split}')
        signal = sosfiltfilt(sos, emg[inside]*1e6, axis=0)
        np.testing.assert_allclose(extract_amplitude_features(signal, starts, window), trial['x'],
                                   rtol=1e-9, atol=1e-8)
        result[split] = {**trial, 'Raw': block_waveform(signal[starts[:, None] + offsets])}
    return result


def raw_scaler(train, pools, variance_floor):
    values = [train[s]['x'][indices] for s, indices in pools.items()]
    mean = np.mean([x.mean(axis=(0, 1, 3)) for x in values], axis=0)
    variance = np.mean([((x-mean[None, None, :, None])**2).mean(axis=(0, 1, 3))
                        for x in values], axis=0)
    return mean, np.where(variance > variance_floor, np.sqrt(variance), 1.)
