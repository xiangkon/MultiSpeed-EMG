"""Offline BHaM filtering on continuous time blocks. No fitted training features."""
from pathlib import Path
import json

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .emg import envelope


CONFIG = Path(__file__).resolve().parents[2] / 'configs/preprocessing/bham.json'


def settings():
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    if (config['sample_rate_hz'] != 3000 or config['phase'] != 'zero_phase_sosfiltfilt'
            or config['display_normalization'] != 'subject_channel_p95_all_recorded_speeds'):
        raise ValueError('Unsupported BHaM clock, filter phase or normalization')
    return config


def filter_signals(time, joints_deg, emg_v, config):
    """Return Position, Velocity and unscaled envelopes (µV) on the input clock."""
    fs = config['sample_rate_hz']
    low = butter(config['joint_order'], config['joint_lowpass_hz'], fs=fs, output='sos')
    edges = np.r_[0, np.flatnonzero(np.diff(time) > 1.5/fs) + 1, len(time)]
    result = np.empty((len(time), 2 + emg_v.shape[1]))
    for left, right in zip(edges, edges[1:]):
        # Reflect before both stages to keep filtfilt transients outside the record.
        pad = min(right-left-1, round(config['reflection_seconds'] * fs))
        if pad < 28:
            raise ValueError(f'Continuous block too short to filter at {time[left]} s')
        def reflect(values):
            return np.pad(values[left:right], ((pad, pad), (0, 0)), mode='reflect')
        result[left:right, :2] = sosfiltfilt(low, reflect(joints_deg), axis=0)[pad:-pad]
        rectified = envelope(reflect(emg_v), config)[pad:-pad]
        result[left:right, 2:] = np.maximum(rectified, 0) * 1e6
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite BHaM filter output')
    return result


def display_scale(blocks):
    """Each channel has one display denominator across the subject's speeds."""
    scale = np.quantile(np.concatenate(blocks), .95, axis=0, method='linear')
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('Invalid BHaM envelope P95')
    return scale
