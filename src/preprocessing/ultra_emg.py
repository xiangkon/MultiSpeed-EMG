"""ULTra-MoCap frame validation and lossless-timing EMG envelope export."""
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from .emg import envelope


CHANNELS = ('IM EMG4', 'IM EMG5', 'IM EMG6')
INPUT_HEADER = 'Frame,Sub Frame,' + ','.join(CHANNELS)
OUTPUT_HEADER = 'Frame,Sub Frame,TIME,' + ','.join(CHANNELS)
ENVELOPE_SUFFIX = '_envelope'
NORMALIZED_SUFFIX = '_envelope_p95'


def validate_config(config):
    """Keep the dataset clock and lack of MVC explicit; validate filter design."""
    if not re.fullmatch(r'[a-z][a-z0-9_]*', config['method_version']):
        raise ValueError('method_version must be an English snake_case name')
    expected = {'sample_rate_hz': 2000, 'frame_rate_hz': 100,
                'samples_per_frame': 20, 'phase': 'zero_phase_sosfiltfilt',
                'normalization': 'none', 'input_unit': 'V', 'output_unit': 'uV',
                'amplitude_scale': 1e6}
    for key, value in expected.items():
        if config[key] != value:
            raise ValueError(f'Unsupported {key}: expected {value!r}')
    fs = config['sample_rate_hz']
    band = config['bandpass_hz']
    if len(band) != 2 or not 0 < band[0] < band[1] < fs / 2:
        raise ValueError('Invalid bandpass frequencies')
    if not 0 < config['lowpass_hz'] < fs / 2:
        raise ValueError('Invalid lowpass frequency')
    for key in ('bandpass_order', 'lowpass_order'):
        if type(config[key]) is not int or not 1 <= config[key] <= 10:
            raise ValueError(f'Invalid filter order: {key}')


def read_emg(path, config):
    """Return original frame/subframe columns, trial-relative seconds and EMG."""
    path = Path(path)
    with path.open(encoding='utf-8-sig') as stream:
        if stream.readline().strip() != INPUT_HEADER:
            raise ValueError(f'Unexpected EMG header: {path}')
        values = np.loadtxt(stream, delimiter=',', ndmin=2)
    if values.shape[1] != 5 or len(values) < 100 or not np.isfinite(values).all():
        raise ValueError(f'Invalid shape, short recording or nonfinite values: {path}')
    clock = values[:, :2]
    if (not np.equal(clock, np.floor(clock)).all()
            or np.any(clock[:, 0] < 1) or np.any(clock[:, 0] > 2**31 - 1)
            or np.any(clock[:, 1] < 0)
            or np.any(clock[:, 1] >= config['samples_per_frame'])):
        raise ValueError(f'Invalid integer frame/subframe values: {path}')
    clock = clock.astype(np.int64)
    indices = clock[:, 0] * config['samples_per_frame'] + clock[:, 1]
    if np.any(np.diff(indices) != 1):
        raise ValueError(f'Missing, duplicated or out-of-order EMG samples: {path}')
    times = (indices - indices[0]) / config['sample_rate_hz']
    return clock, times, values[:, 2:]


def select_inputs(data, subjects=None, exercises=None, trials=None):
    """Discover only raw EMG directories, rejecting unrecognized selectors."""
    data = Path(data).resolve()
    if not data.is_dir():
        raise ValueError(f'Dataset directory does not exist: {data}')
    found = sorted(p for p in data.glob('P[0-9][0-9]/*/EMG/*.csv')
                   if p.is_file() and not p.stem.endswith((ENVELOPE_SUFFIX, NORMALIZED_SUFFIX)))
    for label, requested, key in (
            ('subjects', subjects, lambda p: p.parents[2].name),
            ('exercises', exercises, lambda p: p.parents[1].name),
            ('trials', trials, lambda p: p.stem)):
        if requested:
            missing = set(requested) - {key(p) for p in found}
            if missing:
                raise ValueError(f'Unknown {label} in selected scope: {sorted(missing)}')
            found = [p for p in found if key(p) in requested]
    if not found:
        raise ValueError('No EMG trials selected')
    for path in found:
        if not path.resolve().is_relative_to(data):
            raise ValueError(f'Input escapes the dataset directory: {path}')
    return found


def output_paths(data, output, inputs):
    """Name envelopes separately; allow the dataset itself or an external root."""
    data, output = Path(data).resolve(), Path(output).resolve()
    if output != data and (output.is_relative_to(data) or data.is_relative_to(output)):
        raise ValueError('Distinct input and output roots must not contain one another')
    targets = [(output / p.relative_to(data)).with_name(
        p.stem + ENVELOPE_SUFFIX + p.suffix).resolve() for p in inputs]
    if len(set(targets)) != len(targets):
        raise ValueError('Multiple inputs resolve to the same output')
    for target in targets:
        if not target.is_relative_to(output):
            raise ValueError(f'Output escapes the output directory: {target}')
        if target in {p.resolve() for p in inputs}:
            raise ValueError(f'Output resolves to a raw input: {target}')
    return targets


def verify_output(path, clock, times, signal):
    with Path(path).open(encoding='utf-8') as stream:
        if stream.readline().strip() != OUTPUT_HEADER:
            raise ValueError(f'Unexpected derived EMG header: {path}')
        saved = np.loadtxt(stream, delimiter=',', ndmin=2)
    if (saved.shape != (len(times), 6) or not np.isfinite(saved).all()
            or not np.array_equal(saved[:, :2], clock)
            or not np.allclose(saved[:, 2], times, rtol=0, atol=1e-9)
            or not np.allclose(saved[:, 3:], signal, rtol=1e-10, atol=1e-15)):
        raise ValueError(f'Derived EMG write/read verification failed: {path}')


def write_emg(path, clock, times, signal):
    """Stage in system temp, verify, then create exclusively; never overwrite."""
    path = Path(path)
    with tempfile.TemporaryDirectory(prefix='ultra_emg_') as directory:
        temporary = Path(directory) / 'envelope.csv'
        np.savetxt(temporary, np.column_stack([clock, times, signal]), delimiter=',',
                   header=OUTPUT_HEADER, comments='',
                   fmt=['%d', '%d', '%.12g'] + ['%.12g'] * 3)
        verify_output(temporary, clock, times, signal)
        path.parent.mkdir(parents=True, exist_ok=True)
        created = False
        try:
            with path.open('xb') as target:
                created = True
                with temporary.open('rb') as source:
                    shutil.copyfileobj(source, target)
            verify_output(path, clock, times, signal)
        except BaseException:
            if created:
                path.unlink(missing_ok=True)
            raise


def process_trial(source, target, config):
    clock, times, raw = read_emg(source, config)
    signal = envelope(raw, config) * config['amplitude_scale']
    write_emg(target, clock, times, signal)
    return len(times), float(times[-1])
