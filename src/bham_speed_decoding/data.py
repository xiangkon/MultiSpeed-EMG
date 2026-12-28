"""Build split-local windows from original BHaM time stamps and verified cycles."""
import csv
from itertools import groupby
from pathlib import Path

import h5py
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from src.motion_decoding.features import extract_amplitude_features

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'datasets/BHaM_2026'
SPEEDS = ('slow', 'fast')


def source(subject):
    return DATA / 'data' / f'{subject}_Biodex_RoM_Elbow.h5'


def rows(filename, subject):
    with (DATA / filename).open(encoding='utf-8-sig', newline='') as f:
        return [r for r in csv.DictReader(f) if r['subject'] == subject]


def split_cycles(subject):
    cycles, trials = rows('cycles.csv', subject), rows('trial_bounds.csv', subject)
    result, last = [], 0
    for name, speed in zip(SPEEDS, ('60', '120')):
        block = [r for r in trials if r['nominal_deg_s'] == speed]
        valid = [r for r in cycles if r['nominal_deg_s'] == speed and r['gaps'] == '0']
        if len(valid) not in (4, 5):
            raise ValueError((subject, speed, len(valid)))
        for r, split in zip(valid, ['train']*(len(valid)-2)+['val', 'test']):
            a, b = float(r['start_s']), float(r['end_s'])
            if not (float(block[0]['start_s'])-1.25 <= a < b <= float(block[-1]['end_s'])+1.25
                    and last <= a and a < float(r['turn_s']) < b):
                raise ValueError((subject, speed, a, b, last))
            result.append(dict(speed=name, split=split, cycle=int(r['cycle']), start=a, end=b))
            last = b
    return result


def windows(t, raw, velocity, cycles, cfg):
    # A 20 ms grid advances 60 native ticks and 40 resampled ticks.
    if not np.allclose(np.diff(t)*3000, 1., rtol=0, atol=1e-6):
        raise ValueError('Gap inside a retained segment')
    pad = min(3000, len(t)-1)
    def filtered(z, cutoff, kind):
        sos = butter(cfg['filter_order'], cutoff, btype=kind, fs=3000, output='sos')
        return sosfiltfilt(sos, np.pad(z, ((pad,pad),(0,0)), mode='reflect'), axis=0)[pad:-pad]
    emg = resample_poly(filtered(raw*1e6, cfg['emg_band_hz'], 'bandpass'), 2, 3, axis=0)
    y = np.deg2rad(filtered(velocity[:, None], cfg['velocity_lowpass_hz'], 'lowpass')[:, 0])
    candidates = np.arange(1200, len(t)-600+1, 60)
    picks = []
    for cycle in cycles:
        idx = candidates[(t[candidates-600] >= cycle['start']) & (t[candidates] < cycle['end'])]
        if not len(idx):
            raise ValueError(cycle)
        cycle.update(windows=len(idx), first=float(t[idx[0]]), last=float(t[idx[-1]]))
        picks.append(idx)
    idx = np.concatenate(picks)
    starts = idx//60*40-400
    if not np.allclose(t[idx]-t[0], (starts+400)/2000, rtol=0, atol=1e-8):
        raise ValueError('Clock mismatch')
    x = np.lib.stride_tricks.sliding_window_view(emg, 400, axis=0)[starts]
    return dict(x=x.astype('f'), features=extract_amplitude_features(emg, starts, 400),
                y=y[idx], time=t[idx])


def load(subject, cfg, splits=('train','val')):
    cycles = split_cycles(subject)
    data = {s: {} for s in splits}
    with h5py.File(source(subject), 'r') as h5:
        task = h5[f'{subject}/Biodex_RoM_Elbow']
        e, j = task['Emg/Raw'], task['JointAngles/Raw']
        ec, jc = list(e.attrs['Columns']), list(j.attrs['Columns'])
        if ec[:3] != jc[:3] or ec[:3] != ['time','Frame','SubFrame'] or task.attrs['FrequencyEMG_Hz'] != 3000:
            raise ValueError(subject)
        time = e[:, 0]
        if np.any(np.diff(time) <= 0):
            raise ValueError('Invalid source clock')
        for (speed, split), group in groupby(cycles, lambda c: (c['speed'], c['split'])):
            if split not in splits:
                continue
            blocks = []
            for c in group:
                if not blocks or c['start'] != blocks[-1][-1]['end']:
                    blocks.append([])
                blocks[-1].append(c)
            parts = []
            for block in blocks:
                a, b = np.searchsorted(time, [block[0]['start'], block[-1]['end']])
                x, z = e[a:b], j[a:b]
                if (not np.array_equal(x[:, :3], z[:, :3]) or not np.isfinite(x).all()
                        or not np.isfinite(z).all() or abs(time[a]-block[0]['start']) > 1/3000
                        or abs(time[b-1]-block[-1]['end']) > 1/3000):
                    raise ValueError((subject, block))
                parts.append(windows(time[a:b], x[:, [ec.index(k) for k in cfg['channels']]],
                                     z[:, jc.index('Velocity')], block, cfg))
            data[split][speed] = {k: np.concatenate([v[k] for v in parts]) for k in parts[0]}
    return data, cycles
