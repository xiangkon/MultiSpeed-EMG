"""Propose elbow movement ranges and render full-recording review curves."""
from datetime import datetime
import json
from pathlib import Path
import shutil
import tempfile
from zoneinfo import ZoneInfo

import numpy as np
from scipy.signal import savgol_filter

from .emg import sha256
from .ultra_emg import read_emg
from ..visualization.ultra import read_ik


PARAMETERS = {
    'smoothing_window_frames': 21, 'smoothing_polynomial_order': 3,
    'minimum_speed_deg_s': 5.0, 'relative_speed_p95_fraction': 0.05,
    'maximum_gap_seconds': 0.1, 'minimum_bout_seconds': 0.2,
    'minimum_bout_excursion_deg': 5.0, 'padding_seconds': 0.5,
}


def runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def detect_interval(time, angle, parameters=PARAMETERS):
    """Return inclusive sample bounds; keep all internal pauses and turns."""
    time, angle = np.asarray(time), np.asarray(angle)
    if (len(time) < parameters['smoothing_window_frames'] or angle.shape != time.shape
            or not np.isfinite(angle).all() or not np.isfinite(time).all()
            or not np.allclose(np.diff(time), .01, rtol=.001, atol=1e-8)):
        raise ValueError('Expected finite uniform 100 Hz elbow angle data')
    smoothed = savgol_filter(angle, parameters['smoothing_window_frames'],
                             parameters['smoothing_polynomial_order'])
    velocity = np.gradient(smoothed, time, edge_order=2)
    threshold = max(parameters['minimum_speed_deg_s'],
                    parameters['relative_speed_p95_fraction'] * np.quantile(np.abs(velocity), .95))
    active = np.abs(velocity) >= threshold
    for start, stop in runs(~active):
        if start > 0 and stop < len(active) and (stop-start)*.01 <= parameters['maximum_gap_seconds'] + 1e-9:
            active[start:stop] = True
    bouts = [(start, stop) for start, stop in runs(active)
             if (stop-start)*.01 >= parameters['minimum_bout_seconds'] - 1e-9
             and np.ptp(smoothed[start:stop]) >= parameters['minimum_bout_excursion_deg']]
    if not bouts:
        raise ValueError('No sustained elbow motion found; manual range required')
    motion_start, motion_end = bouts[0][0], bouts[-1][1]-1
    start = int(np.searchsorted(time, time[motion_start] - parameters['padding_seconds'] - 1e-9))
    end = int(np.searchsorted(time, time[motion_end] + parameters['padding_seconds'] + 1e-9,
                               side='right') - 1)
    start, end = max(0, start), min(len(time)-1, end)
    flags = []
    if start == 0:
        flags.append('retained_from_recording_start')
    if end == len(time)-1:
        flags.append('retained_through_recording_end')
    return {'start': start, 'end': end, 'motion_start': motion_start, 'motion_end': motion_end,
            'velocity': velocity, 'speed_threshold_deg_s': float(threshold),
            'bout_count': len(bouts), 'review_flags': flags}


def load_trial(data, subject, trial_name):
    base = data / subject / 'Elbow Flexion'
    paths = {'processed_ik': base / 'Processed IK' / (trial_name + '.csv'),
             'raw_ik': base / 'Raw IK' / (trial_name + '.mot'),
             'raw_marker': base / 'Raw Marker' / (trial_name + '.trc'),
             'raw_emg': base / 'EMG' / (trial_name + '.csv')}
    for path in paths.values():
        if not path.resolve().is_relative_to(data):
            raise ValueError(f'Input escapes dataset: {path}')
    time, angles, _ = read_ik(paths['processed_ik'], paths['raw_ik'])
    angle = np.rad2deg(angles[:, 3])
    marker = np.loadtxt(paths['raw_marker'], delimiter='\t', skiprows=5, usecols=(0, 1), ndmin=2)
    if (not np.isfinite(marker).all() or not np.array_equal(marker[:, 0], np.round(marker[:, 0]))
            or np.any(np.diff(marker[:, 0]) != 1)):
        raise ValueError(f'Invalid source marker frames: {trial_name}')
    index = np.searchsorted(marker[:, 1], time - 1e-8)
    if np.any(index >= len(marker)) or not np.allclose(marker[index, 1], time, rtol=0, atol=1e-8):
        raise ValueError(f'IK and marker frame times do not match: {trial_name}')
    frames = marker[index, 0].astype(int)
    clock, relative, _ = read_emg(paths['raw_emg'], {'samples_per_frame': 20, 'sample_rate_hz': 2000})
    emg_time = relative + (clock[0, 0]-1)/100 + clock[0, 1]/2000
    available = np.flatnonzero((time >= emg_time[0]-1e-9) & (time <= emg_time[-1]+1e-9))
    if len(available) < PARAMETERS['smoothing_window_frames']:
        raise ValueError(f'Insufficient common motion and EMG range: {trial_name}')
    if not np.allclose((frames-1)/100, time, rtol=0, atol=1e-8):
        raise ValueError(f'Marker frames and EMG clock convention conflict: {trial_name}')
    return {'name': trial_name, 'time': time, 'angle': angle, 'frames': frames,
            'clock': clock, 'emg_time': emg_time, 'available': available, 'paths': paths}


def range_record(trial, detection):
    available = trial['available']
    start, end = available[detection['start']], available[detection['end']]
    time = trial['time']
    stop_exclusive = min(float(time[end] + .01), float(trial['emg_time'][-1] + .0005))
    first = int(np.searchsorted(trial['emg_time'], time[start] - 1e-9))
    stop = int(np.searchsorted(trial['emg_time'], stop_exclusive - 1e-9))
    if stop <= first:
        raise ValueError('Empty EMG interval')
    return {
        'review_status': 'pending_manual_review',
        'start_frame': int(trial['frames'][start]), 'end_frame': int(trial['frames'][end]),
        'start_time_seconds': float(time[start]), 'end_time_seconds': float(time[end]),
        'stop_time_exclusive_seconds': stop_exclusive,
        'ik_start_row': int(start+1), 'ik_end_row': int(end+1),
        'emg_start_row': first+1, 'emg_end_row': stop,
        'emg_start_frame': int(trial['clock'][first, 0]),
        'emg_start_subframe': int(trial['clock'][first, 1]),
        'emg_end_frame': int(trial['clock'][stop-1, 0]),
        'emg_end_subframe': int(trial['clock'][stop-1, 1]),
        'detected_motion_start_frame': int(trial['frames'][available[detection['motion_start']]]),
        'detected_motion_end_frame': int(trial['frames'][available[detection['motion_end']]]),
        'speed_threshold_deg_s': detection['speed_threshold_deg_s'],
        'motion_bout_count': detection['bout_count'], 'review_flags': detection['review_flags'],
    }


def plot_subject(subject, trials, records, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex='row', constrained_layout=False)
        for row, trial in enumerate(trials):
            record = records[trial['name']]
            time, angle = trial['time'], trial['angle']
            start, end = record['ik_start_row']-1, record['ik_end_row']-1
            velocity = np.gradient(savgol_filter(angle, 21, 3), time, edge_order=2)
            for column, values in enumerate((angle, velocity)):
                ax = axes[row, column]
                ax.plot(time, values, color='#b8bec5', lw=.9)
                ax.plot(time[start:end+1], values[start:end+1], color='#246698', lw=1)
                ax.axvspan(time[0], time[start], color='#b8bec5', alpha=.15, lw=0)
                ax.axvspan(time[end], time[-1], color='#b8bec5', alpha=.15, lw=0)
                ax.axvline(time[start], color='#267653', ls='--', lw=1.1)
                ax.axvline(time[end], color='#b64f4a', ls='--', lw=1.1)
                ax.set_xlim(time[0], time[-1])
                ax.set_xlabel('Recording time (s)')
                ax.grid(alpha=.17)
                ax.set_ylabel('Elbow angle (deg)' if column == 0 else 'Detection velocity (deg/s)')
            condition = trial['name'].rsplit('_', 1)[-1]
            axes[row, 0].set_title(f'{condition} | retained frames {record["start_frame"]} to '
                                  f'{record["end_frame"]} (inclusive)', loc='left', fontsize=10)
            axes[row, 1].set_title(f'{time[start]:.2f} to {time[end]:.2f} s | '
                                  f'{time[end]-time[start]+.01:.2f} s retained', loc='left', fontsize=10)
            threshold = record['speed_threshold_deg_s']
            axes[row, 1].axhline(threshold, color='#9b7a42', ls=':', lw=.8)
            axes[row, 1].axhline(-threshold, color='#9b7a42', ls=':', lw=.8)
        fig.suptitle(f'{subject} | Elbow flexion | Proposed effective ranges', y=.985, fontsize=15)
        handles = [Line2D([], [], color='#246698', label='Retained data'),
                   Line2D([], [], color='#b8bec5', label='Removed / outside range'),
                   Line2D([], [], color='#267653', ls='--', label='Start (+0.5 s pre-motion context)'),
                   Line2D([], [], color='#b64f4a', ls='--', label='End (+0.5 s post-motion context)')]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .954), ncol=2,
                   frameon=False, fontsize=9)
        fig.subplots_adjust(left=.075, right=.98, top=.875, bottom=.065, hspace=.49, wspace=.20)
        fig.savefig(destination, dpi=170, facecolor='white')
        plt.close(fig)


def extract_ranges(data, config_path, output, *, check_only=False, plot_only=False, overwrite_figures=False):
    data, config_path, output = Path(data).resolve(), Path(config_path).resolve(), Path(output).resolve()
    original = config_path.read_bytes()
    config = json.loads(original.decode('utf-8-sig'))
    if not plot_only and 'effective_motion' in config:
        raise ValueError('Effective ranges already recorded; use --plot-only to render saved selections')
    subjects = sorted(set(config['normalization']['scale_uv']) - set(config['excluded_subjects']))
    section = config.get('effective_motion') if plot_only else {
        'method_version': 'ultra_elbow_motion_range_v1', 'exercise': 'Elbow Flexion',
        'review_status': 'pending_manual_review', 'parameters': PARAMETERS.copy(),
        'created_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), 'timezone': 'Asia/Shanghai',
        'frame_convention': 'Original 100 Hz Raw Marker Frame#; start/end inclusive; rows are 1-based',
        'emg_interval_convention': 'Time interval [start_time_seconds, stop_time_exclusive_seconds)',
        'figure_directory': str(output), 'subjects': {},
    }
    if section is None:
        raise ValueError('No effective motion ranges recorded')
    if not check_only and not overwrite_figures:
        conflicts = [output / f'{subject}.png' for subject in subjects if (output / f'{subject}.png').exists()]
        if conflicts:
            raise ValueError(f'Figure already exists: {conflicts[0]}')
    bundles = []
    for subject in subjects:
        trials, records = [], {} if not plot_only else section['subjects'][subject]['trials']
        for condition in ('Fast', 'Normal', 'Slow'):
            name = f'{subject}_ElbowFlexion_{condition}'
            trial = load_trial(data, subject, name)
            if not plot_only:
                available = trial['available']
                detection = detect_interval(trial['time'][available], trial['angle'][available])
                record = range_record(trial, detection)
                record['source_sha256'] = {path.relative_to(data).as_posix(): sha256(path)
                                            for path in trial['paths'].values()}
                records[name] = record
            else:
                record = records[name]
                frame_start, frame_end = record['start_frame'], record['end_frame']
                indices = np.flatnonzero((trial['frames'] >= frame_start) & (trial['frames'] <= frame_end))
                if (len(indices) == 0 or trial['frames'][indices[0]] != frame_start
                        or trial['frames'][indices[-1]] != frame_end):
                    raise ValueError(f'Saved frame interval is invalid: {name}')
                record = dict(record, ik_start_row=int(indices[0]+1), ik_end_row=int(indices[-1]+1),
                              start_time_seconds=float(trial['time'][indices[0]]),
                              end_time_seconds=float(trial['time'][indices[-1]]))
                records = dict(records, **{name: record})
            trials.append(trial)
            print(f'{name}: frames {record["start_frame"]}-{record["end_frame"]}, '
                  f'{record["start_time_seconds"]:.2f}-{record["end_time_seconds"]:.2f} s', flush=True)
        if not plot_only:
            section['subjects'][subject] = {'trials': records}
        bundles.append((subject, trials, records))
    if check_only:
        return section
    config['effective_motion'] = section
    created = []
    output_existed = output.exists()
    with tempfile.TemporaryDirectory(prefix='ultra_motion_ranges_') as directory:
        temporary = Path(directory)
        for subject, trials, records in bundles:
            plot_subject(subject, trials, records, temporary / f'{subject}.png')
        if config_path.read_bytes() != original:
            raise ValueError('Configuration changed while extracting ranges')
        output.mkdir(parents=True, exist_ok=True)
        try:
            for subject, _, _ in bundles:
                target = output / f'{subject}.png'
                with target.open('wb' if overwrite_figures else 'xb') as stream:
                    created.append(target)
                    with (temporary / f'{subject}.png').open('rb') as source:
                        shutil.copyfileobj(source, stream)
            if not plot_only:
                config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        except BaseException:
            if not plot_only:
                config_path.write_bytes(original)
            if not overwrite_figures:
                for path in created:
                    path.unlink(missing_ok=True)
                if not output_existed and not any(output.iterdir()):
                    output.rmdir()
            raise
    return section
