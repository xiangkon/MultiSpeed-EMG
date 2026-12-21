"""Audit the 0.0 kg flexion recordings before supervised decoding."""

import argparse
import csv
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np
from scipy.io import whosmat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing.elbow_emg_imu import read_emg, sha256
from src.visualization.data import load_trial

SPEEDS = ('slow', 'normal', 'fast')
EMG_HZ = 2000


def write_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def rms(values):
    return float(np.sqrt(np.mean(values**2)))


def find_phases(time, wrist):
    """Locate the 10–90% flexion and 90–10% extension cores using measured tilt."""
    if not np.isfinite(wrist).all() or len(wrist) < 100:
        return None
    baseline = np.median(wrist[time < time[0] + 0.5])
    amplitude = np.quantile(wrist, 0.95) - baseline
    if amplitude <= 0:
        return None
    lower, upper = baseline + amplitude * np.array([0.1, 0.9])
    at_top = np.flatnonzero(wrist >= upper)
    if not len(at_top):
        return None
    before = np.flatnonzero(wrist[:at_top[0]] <= lower)
    after = np.flatnonzero(wrist[at_top[-1]:] <= lower)
    if not len(before) or not len(after):
        return None
    return time[[before[-1] + 1, at_top[0], at_top[-1], at_top[-1] + after[0]]]


def emg_qc(values, channel):
    changes = np.flatnonzero(np.diff(values) != 0) + 1
    runs = np.diff(np.r_[0, changes, len(values)])
    return {
        f'ch{channel}_raw_max_abs_uv': float(np.max(np.abs(values))),
        f'ch{channel}_raw_p99_abs_uv': float(np.quantile(np.abs(values), .99)),
        f'ch{channel}_max_identical_ms': float(runs.max() * 1000 / EMG_HZ),
        f'ch{channel}_flat_ge_20ms': bool(runs.max() >= .020 * EMG_HZ),
        f'ch{channel}_min_code_count': int(np.count_nonzero(values == values.min())),
        f'ch{channel}_max_code_count': int(np.count_nonzero(values == values.max())),
    }


def repeat_lag(imu_time, tilt, envelope, emg_time, overall_offset):
    """Describe activity-correlation lag on one repetition. Never updates alignment."""
    time, tilt = imu_time[::5], tilt[::5]
    lags = overall_offset + np.arange(-25, 26) / 20
    if time[0] + lags[0] < emg_time[0] or time[-1] + lags[-1] > emg_time[-1]:
        return {}
    floor = max(float(np.quantile(envelope, .30)), 1e-6)
    activity = np.log1p(np.maximum(envelope, 0) / floor)
    interpolated = np.interp(time + lags[:, None], emg_time, activity)
    reference = tilt - tilt.mean()
    interpolated -= interpolated.mean(axis=1, keepdims=True)
    score = (interpolated @ reference) / (np.linalg.norm(interpolated, axis=1)
                                           * np.linalg.norm(reference))
    if not np.isfinite(score).any():
        return {}
    index = int(np.nanargmax(score))
    return {'repeat_lag_diagnostic_s': float(lags[index]),
            'repeat_activity_correlation': float(score[index]),
            'repeat_lag_search_boundary': index in (0, len(lags) - 1)}


def audit_repetition(cycle, motion, previous_motion, raw, envelope, emg_time, offset, subject):
    first, stop = (float(cycle[key]) for key in ('cycle_start_seconds',
                                               'cycle_stop_exclusive_seconds'))
    samples = motion[(motion['imu_time_s'] >= first - 1e-7)
                     & (motion['imu_time_s'] < stop - 1e-7)]
    t = samples['imu_time_s']
    angle = samples['elbow_flexion_candidate_deg']
    speed = samples['elbow_flexion_candidate_velocity_rad_s']
    wrist = samples['wrist_flexion_proxy_deg']
    row = dict(cycle, subject=subject, load='0.0kg', session='zero_load_recording',
               imu_invalid_samples=int(np.count_nonzero(samples['imu_clock_valid'] != 1)),
               candidate_sync_offset_s=offset,
               repeat_duration_s=stop-first, usable_for_supervised_decoding=False)
    phase = find_phases(t, wrist)
    if phase is None:
        row['phase_status'] = 'unresolved_core_boundaries'
        return row
    flex_start, flex_end, ext_start, ext_end = phase
    flex = (t >= flex_start) & (t <= flex_end)
    quiet = (t >= first + .2) & (t < flex_start - .2) & np.isfinite(speed)
    actual_speed = speed[flex]
    previous_core = ((previous_motion['imu_time_s'] >= flex_start)
                     & (previous_motion['imu_time_s'] <= flex_end))
    previous_peak = float(np.nanmax(
        previous_motion['elbow_flexion_candidate_velocity_rad_s'][previous_core]
    ))
    emg = (emg_time >= flex_start + offset) & (emg_time < flex_end + offset)
    row.update(phase_status='trajectory_derived_10_90_core',
               flexion_start_s=flex_start, flexion_end_s=flex_end,
               extension_start_s=ext_start, extension_end_s=ext_end,
               flexion_10_90_s=flex_end-flex_start, top_interval_s=ext_start-flex_end,
               extension_90_10_s=ext_end-ext_start,
               flexion_angle_change_deg=float(angle[flex][-1]-angle[flex][0]),
               flexion_peak_velocity_rad_s=float(np.nanmax(actual_speed)),
               flexion_peak_velocity_v2_rad_s=previous_peak,
               flexion_velocity_rms_rad_s=rms(actual_speed[np.isfinite(actual_speed)]),
               flexion_negative_velocity_pct=100 * float(np.mean(actual_speed[np.isfinite(actual_speed)] < 0)),
               candidate_emg_samples=int(emg.sum()),
               candidate_flexion_windows_after_200ms_edge_each_side=max(
                   0, int(np.floor((flex_end - flex_start - .6 + 1e-9) / .02)) + 1))
    if previous_peak > 0:
        row['flexion_peak_velocity_change_v3_vs_v2_pct'] = 100 * (
            row['flexion_peak_velocity_rad_s'] / previous_peak - 1)
    if quiet.sum() > 10:
        v = speed[quiet]
        row['pre_flexion_velocity_mad_rad_s'] = float(1.4826*np.median(np.abs(v-np.median(v))))
    if emg.any():
        for channel in (1, 4):
            qc = emg_qc(raw[emg, channel - 1], channel)
            row.update(qc)
    row.update(repeat_lag(t, samples['wrist_inclination_deg'], envelope[:, 0], emg_time, offset))
    return row


def audit_subject(path, dataset, manifest, number):
    subject = f'S{number}'
    trial = manifest['trials'][subject]
    if not all(sha256(dataset / item['path']) == item['sha256'] for item in trial['sources'].values()):
        raise ValueError(f'{subject}: raw source hash mismatch')
    if not all(sha256(path / name) == digest for name, digest in trial['derived_sha256'].items()):
        raise ValueError(f'{subject}: derived file hash mismatch')
    raw_path = dataset / trial['sources']['emg']['path']
    raw = read_emg(raw_path)
    variables = sorted(key for key, _, _ in whosmat(raw_path))
    with np.load(path / 'emg_uv.npz', allow_pickle=False) as arrays:
        envelope, time = arrays['envelope_uv'], arrays['time_s']
        if raw.shape != envelope.shape or not np.allclose(np.diff(time), 1 / EMG_HZ):
            raise ValueError(f'{subject}: unexpected EMG shape or time step')
    motion = np.genfromtxt(path / 'kinematics_100hz.csv', names=True, delimiter=',')
    previous_motion = np.genfromtxt(path.parent.with_name('v2') / subject / 'kinematics_100hz.csv',
                                    names=True, delimiter=',')
    with (path / 'cycles.csv').open(encoding='utf-8', newline='') as stream:
        cycles = list(csv.DictReader(stream))
    alignment = trial['alignment']
    offset = alignment['overall']['emg_minus_imu_lag_seconds']
    repeats = [audit_repetition(cycle, motion, previous_motion, raw, envelope, time, offset, subject)
               for cycle in cycles]
    devices = trial['devices']
    lag_values = [r['repeat_lag_diagnostic_s'] for r in repeats if 'repeat_lag_diagnostic_s' in r]
    sync = {
        'subject': subject, 'load': '0.0kg', 'common_trigger_evidence': 'none_in_local_files_or_description',
        'mat_variables': ';'.join(variables), 'method': alignment['method'],
        'offset_diagnostic_s': offset, 'whole_record_activity_r': alignment['overall']['pearson_r'],
        'block_lag_spread_s': alignment['block_lag_spread_seconds'],
        'emg_duration_s': float(time[-1]), 'imu_duration_s': float(np.ptp(motion['imu_time_s'])),
        'wrist_inferred': trial['kinematics_qc']['wrist_device_inferred'],
        'proximal_inferred': trial['kinematics_qc']['proximal_device_inferred'],
        'between_system_clock_drift': 'unverified_no_independent_anchors',
        'alignment_error': 'unverified_no_independent_anchors',
    }
    for role in ('wrist', 'proximal'):
        diagnostic = devices[sync[f'{role}_inferred']]
        for key, value in diagnostic.items():
            sync[f'{role}_{key}'] = value
    for speed, group in alignment['blocks'].items():
        sync[f'{speed}_diagnostic_s'] = group['emg_minus_imu_lag_seconds']
    if lag_values:
        low, high = np.quantile(lag_values, [.1, .9])
        sync.update(repeat_lag_p10_s=low, repeat_lag_p90_s=high,
                    repeat_lag_search_edge_count=sum(r.get('repeat_lag_search_boundary', False)
                                                     for r in repeats))
    audit = {
        'subject': subject, 'load': '0.0kg', 'session': 'zero_load_recording',
        'raw_emg_samples': len(raw), 'raw_emg_sample_rate_hz': EMG_HZ,
        'imu_rows_total': sum(d['rows'] for d in devices.values()),
        'skin_preparation_exception': subject == 'S6',
        'angle_method': trial['kinematics_qc']['elbow_angle_method'],
        'angle_reference_status': 'segment_mounting_and_reference_unverified',
        'emg_saturation_status': 'hardware_input_rails_not_documented',
        'supervised_status': 'blocked_sync_and_label_verification',
    }
    for channel in (1, 4):
        audit.update(emg_qc(raw[:, channel-1], channel))
    for kind, item in trial['sources'].items():
        audit[f'{kind}_source'] = item['path']
        audit[f'{kind}_sha256'] = item['sha256']
    return audit, sync, repeats


def summarize(audits, repeats):
    grouped = defaultdict(list)
    for row in repeats:
        grouped[row['subject'], row['protocol_speed']].append(row)
    summaries = []
    for audit in audits:
        subject = audit['subject']
        for speed in SPEEDS:
            group = grouped[subject, speed]
            resolved = [r for r in group if r['phase_status'] == 'trajectory_derived_10_90_core']
            row = dict(audit, protocol_speed=speed, candidate_repetitions=len(group),
                       trajectory_resolved=len(resolved), supervised_eligible=0,
                       invalid_clock_cycles=sum(r['imu_clock_gap_in_cycle']=='True' for r in group))
            for metric in ('flexion_10_90_s', 'flexion_velocity_rms_rad_s',
                           'flexion_peak_velocity_rad_s', 'relative_angle_candidate_rom_deg',
                           'relative_angle_rom_before_1hz_deg', 'direct_relative_twist_rom_deg',
                           'flexion_negative_velocity_pct', 'flexion_peak_velocity_change_v3_vs_v2_pct',
                           'candidate_flexion_windows_after_200ms_edge_each_side'):
                if resolved:
                    values = [float(r[metric]) for r in resolved]
                    row.update({f'{metric}_{suffix}': func(values) for suffix, func in
                                [('min', min), ('median', np.median), ('max', max)]})
            summaries.append(row)
    return summaries


def plot_example(version, output, repeats):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.visualization.plotting import configure_fonts

    trial = load_trial(version / 'S1', 'elbow')
    t_emg, envelope = trial.processed_emg()
    configure_fonts()
    fig, ax = plt.subplots(3, 3, figsize=(11, 6.7), sharex='col', sharey='row')
    selected = [r for r in repeats if r['subject'] == 'S1' and r['cycle'] in ('3', '8', '13')]
    for column, row in enumerate(selected):
        start, stop = (float(row[key]) for key in ('cycle_start_seconds',
                                                  'cycle_stop_exclusive_seconds'))
        motion = (trial.time >= start) & (trial.time < stop)
        emg = (t_emg >= start) & (t_emg < stop)
        ax[0, column].plot(trial.time[motion]-start, np.rad2deg(trial.angles[motion, 0]),
                           color='#9d451e')
        ax[0, column].set_title({'slow':'慢速', 'normal':'常速', 'fast':'高速'}
                                [row['protocol_speed']])
        for index, channel in enumerate((0, 3), 1):
            ax[index, column].plot(t_emg[emg]-start, envelope[emg, channel], color='#265b77')
        for axis in ax[:, column]:
            if 'flexion_start_s' in row:
                for left, right, color in [('flexion_start_s', 'flexion_end_s', '#dbede5'),
                                           ('flexion_end_s', 'extension_start_s', '#f4ecd5'),
                                           ('extension_start_s', 'extension_end_s', '#e1ebf5')]:
                    axis.axvspan(row[left]-start, row[right]-start, color=color, zorder=0)
            axis.set_xlim(0, stop-start)
        ax[-1, column].set_xlabel('相对周期起点的时间 (s)')
    for axis, title in zip(ax[:, 0], ['候选肘角度 (°)', 'CH1 包络 (μV)', 'CH4 包络 (μV)']):
        axis.set_ylabel(title)
    fig.suptitle('S1 · 0.0 kg · 屈伸分段与双通道 EMG', x=.09, ha='left', weight='bold')
    fig.text(.09, .025, '绿色：10–90% 屈曲核心段   浅黄：上位区间   蓝色：90–10% 伸展核心段'
                       '   |   EMG 为候选对齐，缺少独立同步基准', color='#47586a')
    fig.subplots_adjust(left=.09, right=.98, top=.88, bottom=.11, wspace=.12, hspace=.19)
    fig.savefig(output / 'S1_phase_qc.png', dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'datasets' / 'Elbow-EMG-IMU')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    version = args.dataset / 'processed' / '0.0kg' / 'v3'
    manifest = json.loads((version / 'manifest.json').read_text(encoding='utf-8'))
    audits, syncs, repetitions = [], [], []
    for number in range(1, 7):
        audit, sync, rows = audit_subject(version / f'S{number}', args.dataset, manifest, number)
        audits.append(audit)
        syncs.append(sync)
        repetitions.extend(rows)
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    output = args.output or ROOT / 'outputs' / 'Elbow-EMG-IMU' / 'data_qc' / f'node1_0kg_{stamp}'
    output.mkdir(parents=True, exist_ok=False)
    write_table(output / 'data_manifest.csv', summarize(audits, repetitions))
    write_table(output / 'sync_qc.csv', syncs)
    write_table(output / 'repetition_index.csv', repetitions)
    plot_example(version, output, repetitions)
    print(output)


if __name__ == '__main__':
    main()
