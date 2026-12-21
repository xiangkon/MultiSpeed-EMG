"""Quesada EMG envelope processing and timestamp-based comparison."""
from pathlib import Path
import hashlib

import numpy as np
from scipy.signal import butter, sosfiltfilt


CHANNELS = ('DELTAnt', 'DELTMed', 'DELTPost', 'PECT', 'LATI', 'TRILong',
            'TRILat', 'TRIMed', 'BICLong', 'BICShort', 'BRA', 'BRD')
HEADER = 'TIME,' + ','.join(CHANNELS)


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_emg(path, sample_rate):
    """Reject malformed signals; accept MVC's small documented clock error."""
    path = Path(path)
    with path.open(encoding='utf-8-sig') as stream:
        if stream.readline().strip() != HEADER:
            raise ValueError(f'Unexpected EMG header: {path}')
        values = np.loadtxt(stream, delimiter=',', ndmin=2)
    if values.shape[1] != 13 or len(values) < 100 or not np.isfinite(values).all():
        raise ValueError(f'Invalid shape, short recording or nonfinite values: {path}')
    steps = np.diff(values[:, 0])
    if not np.allclose(steps, 1 / sample_rate, rtol=1e-3, atol=1e-9):
        raise ValueError(f'Nonuniform or unexpected sampling interval: {path}')
    return values


def validate_config(config):
    if (config['sample_rate_hz'] != 2000
            or config['phase'] != 'zero_phase_sosfiltfilt'
            or config['mvc_rule'] != 'maximum_of_provided_elbow_and_shoulder_per_channel'):
        raise ValueError('Unsupported sample rate, phase or MVC rule')
    name = config['output_filename']
    if Path(name).name != name or name != 'emgFilt2000.csv':
        raise ValueError('Output must be the dedicated derived file emgFilt2000.csv')
    fs = config['sample_rate_hz']
    if not 0 < config['bandpass_hz'][0] < config['bandpass_hz'][1] < fs / 2:
        raise ValueError('Invalid bandpass frequencies')
    if not 0 < config['lowpass_hz'] < fs / 2:
        raise ValueError('Invalid lowpass frequency')
    for key in ('bandpass_order', 'lowpass_order'):
        if not isinstance(config[key], int) or not 1 <= config[key] <= 10:
            raise ValueError(f'Invalid filter order: {key}')
    cmp = config['comparison']
    if (cmp['edge_exclusion_seconds'] < 0 or cmp['lag_diagnostic_max_seconds'] < 0
            or not -1 <= cmp['minimum_pearson_r'] <= 1
            or cmp['maximum_relative_rmse'] <= 0):
        raise ValueError('Invalid comparison settings')


def envelope(signal, config):
    fs = config['sample_rate_hz']
    band = butter(config['bandpass_order'], config['bandpass_hz'],
                  btype='bandpass', fs=fs, output='sos')
    low = butter(config['lowpass_order'], config['lowpass_hz'], fs=fs, output='sos')
    result = sosfiltfilt(low, np.abs(sosfiltfilt(band, signal, axis=0)), axis=0)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite filter output')
    return result


def mvc_scale(subject, config):
    """Use supplied MVC peaks, avoiding a second bandpass on smooth MVC files."""
    sources = [subject / 'MVC' / f'emgMVC{joint}.csv' for joint in ('Elbow', 'Shoulder')]
    values = [read_emg(p, config['sample_rate_hz']) for p in sources]
    peaks = np.maximum(values[0][:, 1:].max(axis=0), values[1][:, 1:].max(axis=0))
    if np.any(peaks <= 0):
        raise ValueError(f'Nonpositive MVC scale: {subject}')
    details = []
    for path, data in zip(sources, values):
        details.append({'path': str(path), 'sha256': sha256(path), 'rows': len(data),
                        'median_step_seconds': float(np.median(np.diff(data[:, 0]))),
                        'channel_maxima': data[:, 1:].max(axis=0).tolist(),
                        'difference_std_over_signal_std': (
                            np.std(np.diff(data[:, 1:], axis=0), axis=0)
                            / np.maximum(np.std(data[:, 1:], axis=0), 1e-15)).tolist()})
    return peaks, details


def correlation(x, y):
    if np.std(x) < 1e-14 or np.std(y) < 1e-14:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def compare(times, signals, reference, config):
    """Sample the 3 Hz envelope at reference times, never align by row index."""
    rt = reference[:, 0]
    if rt[0] < times[0] - 1e-8 or rt[-1] > times[-1] + 1e-8:
        raise ValueError('Reference extends outside the raw recording')
    aligned = np.column_stack([np.interp(rt, times, x) for x in signals.T])
    cfg = config['comparison']
    margin = cfg['edge_exclusion_seconds']
    interior = (rt >= max(rt[0], times[0]) + margin) & (rt <= min(rt[-1], times[-1]) - margin)
    if interior.sum() < 100:
        raise ValueError('Not enough interior comparison samples')
    records = []
    max_lag = int(round(cfg['lag_diagnostic_max_seconds'] * 100))
    for region, mask in [('full', np.ones(len(rt), dtype=bool)), ('interior', interior)]:
        for channel, name in enumerate(CHANNELS):
            x, y = aligned[mask, channel], reference[mask, channel + 1]
            rmse = float(np.sqrt(np.mean((x - y) ** 2)))
            denom = float(np.sqrt(np.mean(y ** 2)))
            relative = rmse / denom if denom > 1e-14 else None
            r = correlation(x, y)
            row = {'region': region, 'channel': name, 'samples': len(x), 'pearson_r': r,
                   'rmse': rmse, 'relative_rmse': relative, 'bias': float(np.mean(x-y)),
                   'similar': r is not None and relative is not None
                       and r >= cfg['minimum_pearson_r'] and relative <= cfg['maximum_relative_rmse'],
                   'best_lag_seconds': None, 'lag_corrected_r_diagnostic_only': None}
            if region == 'interior':
                candidates = []
                for lag in range(-max_lag, max_lag + 1):
                    shifted = rt[mask] + lag / 100
                    if shifted[0] < times[0] or shifted[-1] > times[-1]:
                        continue
                    score = correlation(np.interp(shifted, times, signals[:, channel]), y)
                    if score is not None:
                        candidates.append((score, lag))
                if candidates:
                    score, lag = max(candidates, key=lambda z: (z[0], -abs(z[1])))
                    row.update(best_lag_seconds=lag / 100, lag_corrected_r_diagnostic_only=score)
            records.append(row)
    return records


def write_emg(path, times, signal):
    """Atomic CSV write with sufficient precision and unchanged raw timestamps."""
    path = Path(path)
    temporary = path.with_suffix('.csv.tmp')
    created = False
    try:
        with temporary.open('x', encoding='utf-8', newline='') as stream:
            created = True
            np.savetxt(stream, np.column_stack([times, signal]), delimiter=',',
                       header=HEADER, comments='', fmt=['%.12g'] + ['%.10g'] * 12)
        temporary.replace(path)
    finally:
        if created:
            temporary.unlink(missing_ok=True)
