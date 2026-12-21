"""Subject/channel P95 scaling of saved ULTra elbow envelopes in microvolts."""
import json
from datetime import datetime
from pathlib import Path
import shutil
import tempfile
from zoneinfo import ZoneInfo

import numpy as np

from .emg import sha256
from .ultra_emg import (CHANNELS, ENVELOPE_SUFFIX, NORMALIZED_SUFFIX, OUTPUT_HEADER,
                        read_emg, select_inputs, write_emg)


def read_envelope(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        if stream.readline().strip() != OUTPUT_HEADER:
            raise ValueError(f'Unexpected envelope header: {path}')
        saved = np.loadtxt(stream, delimiter=',', ndmin=2)
    if saved.shape[1] != 6 or not np.isfinite(saved).all():
        raise ValueError(f'Invalid saved envelope: {path}')
    return saved


def fit_p95(signals):
    """Pool all trial samples with equal sample weights, independently per channel."""
    values = np.concatenate(signals, axis=0)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError('Expected finite three-channel envelopes')
    scale = np.quantile(values, .95, axis=0, method='linear')
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('Nonpositive P95; inspect the affected channel')
    return scale


def normalize_elbow(data, config, *, check_only=False):
    """Fit on all subjects' complete elbow trials; preserve source envelopes."""
    expected = {'method_version': 'ultra_elbow_p95_v1', 'exercise': 'Elbow Flexion',
                'quantile': .95, 'quantile_method': 'linear',
                'fit_scope': 'all_samples_per_subject_channel', 'input_unit': 'uV',
                'output_unit': 'dimensionless', 'clip': False}
    if config != expected:
        raise ValueError('Unsupported P95 normalization configuration')
    data = Path(data).resolve()
    record_path = data / 'emg_envelope_p95.json'
    if record_path.exists() or record_path.is_symlink():
        raise ValueError(f'Normalization record already exists: {record_path}')
    units_path = data / 'emg_envelope_units.json'
    units = json.loads(units_path.read_text(encoding='utf-8'))
    if units['status'] != 'complete' or units['output_unit'] != 'uV':
        raise ValueError('Source envelopes must be confirmed microvolt data')
    unit_records = {r['path']: r for r in units['files']}
    inputs = select_inputs(data, exercises=[config['exercise']])
    groups = {}
    for raw in inputs:
        source = raw.with_stem(raw.stem + ENVELOPE_SUFFIX)
        target = raw.with_stem(raw.stem + NORMALIZED_SUFFIX)
        if target.exists() or target.is_symlink():
            raise ValueError(f'Normalized output already exists: {target}')
        if not source.resolve().is_relative_to(data) or source.is_symlink():
            raise ValueError(f'Envelope escapes dataset: {source}')
        groups.setdefault(raw.parents[2].name, []).append((raw, source, target))
    summary = {'config': config, 'channels': list(CHANNELS),
               'started_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
               'timezone': 'Asia/Shanghai', 'numpy_version': np.__version__,
               'fit_scope': config['fit_scope'], 'source_unit': 'uV',
               'output_unit': 'dimensionless', 'units_record_sha256': sha256(units_path),
               'status': 'validated' if check_only else 'complete', 'subjects': {}, 'files': []}
    # Stage every output before writing to the dataset. Roll back newly created files on failure.
    created = []
    try:
        with tempfile.TemporaryDirectory(prefix='ultra_elbow_p95_') as directory:
            staged = []
            for subject, trials in groups.items():
                saved_trials = []
                for raw, source, target in trials:
                    relative = source.relative_to(data).as_posix()
                    unit_record = unit_records.get(relative)
                    if unit_record is None or sha256(source) != unit_record['after_sha256']:
                        raise ValueError(f'Unconfirmed or changed microvolt envelope: {source}')
                    if sha256(raw) != unit_record['raw_sha256']:
                        raise ValueError(f'Raw input changed: {raw}')
                    saved = read_envelope(source)
                    clock, time, _ = read_emg(raw, {'samples_per_frame': 20, 'sample_rate_hz': 2000})
                    if (saved.shape[0] != len(time) or not np.array_equal(saved[:, :2], clock)
                            or not np.allclose(saved[:, 2], time, rtol=0, atol=1e-9)):
                        raise ValueError(f'Envelope clock mismatch: {source}')
                    saved_trials.append(saved)
                scale = fit_p95([v[:, 3:] for v in saved_trials])
                summary['subjects'][subject] = {'p95_uV': scale.tolist(),
                    'samples': sum(len(v) for v in saved_trials), 'trials': len(trials)}
                print(f'{subject}: P95 [uV] = {scale.tolist()}', flush=True)
                for (raw, source, target), saved in zip(trials, saved_trials):
                    info = {'source': source.relative_to(data).as_posix(),
                            'output': target.relative_to(data).as_posix(), 'subject': subject,
                            'source_sha256': unit_records[source.relative_to(data).as_posix()]['after_sha256'],
                            'raw_path': raw.relative_to(data).as_posix(),
                            'raw_sha256': unit_records[source.relative_to(data).as_posix()]['raw_sha256'],
                            'rows': len(saved)}
                    if not check_only:
                        temporary = Path(directory) / f'{len(staged):03d}.csv'
                        write_emg(temporary, saved[:, :2], saved[:, 2], saved[:, 3:] / scale)
                        if not np.array_equal(read_envelope(temporary)[:, :3], saved[:, :3]):
                            raise ValueError(f'Clock or time changed: {source}')
                        info['output_sha256'] = sha256(temporary)
                        staged.append((temporary, target))
                    summary['files'].append(info)
            if not check_only:
                # Recheck sources after fitting and staging, before committing any output.
                for info in summary['files']:
                    if sha256(data / info['source']) != info['source_sha256']:
                        raise ValueError('Source modified while computing P95')
                for temporary, target in staged:
                    with target.open('xb') as stream:
                        created.append(target)
                        with temporary.open('rb') as source_stream:
                            shutil.copyfileobj(source_stream, stream)
                    if sha256(target) != sha256(temporary):
                        raise ValueError(f'Output checksum mismatch: {target}')
                for info in summary['files']:
                    if (sha256(data / info['source']) != info['source_sha256']
                            or sha256(data / info['raw_path']) != info['raw_sha256']):
                        raise ValueError('Source or raw input changed during normalization')
                with record_path.open('x', encoding='utf-8') as stream:
                    created.append(record_path)
                    json.dump(summary, stream, ensure_ascii=False, indent=2)
                    stream.write('\n')
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise
    return summary
