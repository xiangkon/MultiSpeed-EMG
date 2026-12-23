"""ULTra-MoCap study populations, in participant order."""

SUBJECTS = [f'P{i:02d}' for i in range(2, 14)]
LEGACY_SUBJECTS = [p for p in SUBJECTS if p != 'P05']


def waveform_cohort(archived, jobs, identity):
    """Match every split of the current cohort to the two archived reference sets."""
    from pathlib import Path
    from .data import ROOT, SPEEDS, configured_path, read_json, sha256, verify_dataset

    config = ROOT/'configs/ultra_speed_decoding/waveform_cohort.json'
    spec = read_json(config)
    path = configured_path(spec['dataset_manifest'])
    data = verify_dataset(path, check_files=True)
    extra = configured_path(spec['p05_run'])
    added = read_json(extra/'data/manifest.json')
    record = read_json(extra/'manifest.json')
    if (archived['subjects'] != LEGACY_SUBJECTS or added['subjects'] != ['P05']
            or data['subjects'] != SUBJECTS or record['status'] != 'evaluated'
            or data['config'] != archived['config'] or added['config'] != data['config']
            or data['files'] != {**archived['files'], **added['files']}
            or data['source_dataset_config_sha256'] != sha256(Path(data['dataset_config_path']))
            or sha256(extra/'p05_metrics.csv') != record['files']['p05_metrics.csv']):
        raise ValueError('Waveform cohort does not match the confirmed P02–P13 splits')
    identity.update(cohort=spec, archived_dataset_sha256=identity['dataset_sha256'],
                    dataset_sha256=sha256(path), p05_manifest_sha256=sha256(extra/'manifest.json'),
                    p05_data_sha256=sha256(extra/'data/manifest.json'))
    identity['code']['src/ultra_speed_decoding/cohort.py'] = sha256(Path(__file__))
    for c in (*SPEEDS, 'mixed'):
        jobs[f'P05/{c}'] = {'schedule_reference': str(extra/'Full')}
    return path, data, extra


def extend_reference(destination, archived, p05_metrics, model=None):
    """Assemble the matching four-by-three reference in temporary storage."""
    import csv
    from collections import defaultdict
    import numpy as np
    from .evaluation import write_csv
    from .extended_evaluation import H1_METRICS, _matrix
    from .gtca_loss_evaluation import _checked_results

    _checked_results(archived)
    groups = defaultdict(list)
    seeds = []
    for path in (archived/'subject_metrics.csv', p05_metrics):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                if row.get('speed_bin', 'all') != 'all' or row['test_speed'] == 'pooled':
                    continue
                if path == p05_metrics and model:
                    wanted = 'Full' if model == 'A6' and row['condition'] != 'mixed' else model
                    if row['model'] != wanted:
                        continue
                trial = {k: row[k] for k in ('subject','condition','test_speed','sample_count','target_rms')}
                values = {m: float(row[m]) for m in H1_METRICS}
                seeds.append(dict(**trial, seed=row['seed'], speed_bin='all', **values))
                groups[tuple(trial.items())].append(values)
    means = [dict(fields, speed_bin='all', seed_count=len(group),
                  **{m:float(np.mean([r[m] for r in group])) for m in H1_METRICS})
             for fields,group in groups.items()]
    if sorted({r['subject'] for r in means}) != SUBJECTS:
        raise ValueError(f'Incomplete reference for {model}')
    destination.mkdir()
    write_csv(destination/'subject_metrics.csv', seeds)
    write_csv(destination/'subject_seed_means.csv', means)
    write_csv(destination/'h1_performance_matrices.csv', _matrix(means))
    _checked_results(destination)
    return destination
