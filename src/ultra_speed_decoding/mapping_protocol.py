"""Frozen common-grid data, paired draw plans and archived W200 qualification."""
import csv
from pathlib import Path

import numpy as np
import torch

from src.preprocessing.emg import sha256
from . import window_round1 as window
from .data import ROOT, SPEEDS, configured_path, digest, read_json
from .evaluation import speed_bin
from .mapping_models import build
from .moe import state_hash
from .training import select_pools
from .window_common import array_hash


def context(spec):
    run = configured_path(spec['window_run'])
    screen = read_json(run/'window_screen_manifest.json')
    common_path = run/'data/window_common_manifest.json'
    common = read_json(common_path)
    _, _, data, base = window.context(screen['config'])
    if (spec['subjects'] != ['P03','P04','P07','P09','P10','P13'] or spec['seeds'] != [0,1]
            or any(spec[k] != screen['config'][k] for k in ('subjects','seeds','training'))
            or screen['base_td'] != base or base['matched_to'] is not None
            or common['original_fingerprint'] != data['fingerprint']
            or screen['common_manifest_sha256'] != sha256(common_path)
            or screen['selection'] != 'equal_trial_unweighted_validation_MSE'
            or read_json(run/'run_status.json')['state'] != 'completed'
            or spec['D']['first_extra'] != 'slow' or spec['D']['models'] != ['D0','D1','D2']
            or spec['D']['conditional'] != 'D1N' or spec['D']['heads'] != ['H-S','H-M']
            or spec['E']['models'] != ['E0','E1','E2','E3']
            or [spec['E'][k] for k in ('early_rows','recent_rows','selection_permutations',
                                       'evaluation_permutations')] != [15,5,5,10]):
        raise ValueError('Stage 2 configuration or W200 data protocol differs')
    return run, screen, common


def load(ctx, subject):
    root, screen, common = ctx
    return window.load_subject(root/'data', common, screen['config'], subject, 'W200')


def combine(parts):
    merged = window.td.flattened(parts)
    for key in ('tick','cycle_in_split','speed_bin','emg_end_index_in_effective_trial'):
        merged[key] = np.concatenate([parts[s][key] for s in SPEEDS])
    merged['trial_id'] = np.repeat([parts[s]['trial_id'].item() for s in SPEEDS],
                                   [len(parts[s]['y']) for s in SPEEDS])
    return merged


def keys(data):
    return {k:v for k,v in data.items() if k != 'x'}


def audit_subject(ctx, subject, train, valid, scaler):
    _, screen, common = ctx
    rows = []
    for speed in SPEEDS:
        scope = screen['split_scope'][subject][speed]
        if scope['train']['stop_time_exclusive'] > scope['validation']['start_time'] + 1e-8:
            raise ValueError('Overlapping splits')
        for split, parts in [('train', train), ('validation', valid)]:
            d = parts[speed]
            segment = scope[split]
            t = d['tick']
            cycles = np.searchsorted(segment['cycle_boundaries_seconds'], d['time']+1e-8, side='right')-1
            np.testing.assert_array_equal(cycles, d['cycle_in_split'])
            np.testing.assert_array_equal(speed_bin(d['y'], common['speed_bins'][subject]), d['speed_bin'])
            np.testing.assert_allclose(t/100, d['time'], atol=1e-8, rtol=0)
            if (np.any(np.diff(t) <= 0) or t[0]/100-.2 < segment['start_time']-1e-8
                    or t[-1]/100 >= segment['stop_time_exclusive'] or d['x'].shape != (len(t),3,2,20)
                    or not np.isfinite(d['x']).all() or not np.isfinite(d['y']).all()):
                raise ValueError(f'Invalid W200 history: {subject}/{speed}/{split}')
            low = d['speed_bin'] == 1
            pairs = low[1:] & low[:-1] & (np.diff(t)==2)
            rows.append(dict(subject=subject, split=split, trial=speed, trial_id=d['trial_id'].item(),
                             windows=len(t), pairs=int(pairs.sum()), within=int((pairs & (np.diff(cycles)==0)).sum()),
                             scaler_sha256=digest(scaler), keys_sha256=array_hash(t,cycles,d['y'],t-20),
                             **{f'bin{i}':int((d['speed_bin']==i).sum()) for i in range(4)}))
    return rows


def plans(train, base, seed):
    pools = select_pools(train, base, seed)
    batches, checksum = window.td.schedule(pools, base['training'], seed)
    offsets = np.cumsum([0] + [len(pools[s]) for s in SPEEDS[:-1]])
    e = np.array([np.concatenate([idx+offset for idx,offset in zip(batch,offsets)]) for batch in batches])
    d = np.empty_like(e)
    full = np.empty_like(e)
    slow_n = np.empty(len(d), dtype=np.int64)
    generators = [np.random.default_rng([seed, 210, i]) for i in range(4)]
    for step in range(len(d)):
        counts = [21 + int(step % 3 == i) for i in range(3)]
        slow_n[step] = n = counts[0]
        d[step] = np.concatenate([rng.choice(pools[s], size=count) + offset for rng,s,count,offset
                                  in zip(generators,SPEEDS,counts,offsets)])
        full[step,:n] = d[step,:n]
        full[step,n:] = generators[-1].choice(pools['slow'], size=64-n)
    mask = np.arange(64) < slow_n[:,None]
    if (slow_n.sum()!=106667 or not np.array_equal(d[mask], full[mask])
            or not np.array_equal(d < offsets[1], mask) or np.any(full >= offsets[1])):
        raise ValueError('D exposure mismatch')
    return dict(D0=full, D2=d, slow_n=slow_n, E=e), checksum


def check_wrapper(root, screen, spec, folder, result, subject, seed):
    """Accept the shared feature-screen wrapper only with a verified F0→W200 link."""
    current = sha256(Path(window.__file__))
    if current == screen['code']['window_round1.py']:
        return 'original W200'
    features = configured_path(spec['feature_run'])
    snapshot = read_json(features/'feature_screen_manifest.json')
    f0 = window.td.load_result(features,'F0',subject,seed)
    if (snapshot['code']['window_round1.py'] != current or snapshot['base'] != screen['base_td']
            or snapshot['window_screen_sha256'] != sha256(root/'window_screen_manifest.json')
            or snapshot['window_common_sha256'] != screen['common_manifest_sha256']
            or not f0 or not f0['fit']['reused_from'] or Path(f0['fit']['reused_from']) != folder
            or f0['fit']['reused_model_sha256'] != result['files']['model.pt']
            or any(f0['fit'][key]!=result['fit'][key] for key in
                   ('initialization_sha256','batch_sha256','selected_step','completed_updates'))):
        raise ValueError('Unverified window training wrapper')
    with np.load(folder/'validation_predictions.npz') as predicted, np.load(
            features/'fits/F0'/subject/f'seed_{seed}'/'validation_predictions.npz') as archived:
        for key in ('predicted_rad_s','actual_rad_s','ik_tick','trial_id','cycle_in_split','speed_bin'):
            np.testing.assert_array_equal(predicted[key],archived[key])
    return 'F0 wrapper with archived W200 reuse and identical prediction keys/values'


def qualify(ctx, spec, subject, seed, valid, scaler, checksum, device):
    root, screen, common = ctx
    model = build('E0', spec, screen['base_td']['network'], scaler, seed)
    info = dict(subject=subject, seed=seed, initialization_sha256=state_hash(model.state_dict()),
                batch_sha256=checksum, eligible=False)
    folder = root/'fits/W200'/subject/f'seed_{seed}'
    try:
        result = window.td.load_result(root,'W200',subject,seed)
        if result is None:
            raise ValueError('Missing W200 result')
        fit = result['fit']
        checkpoint = torch.load(folder/'model.pt', map_location='cpu', weights_only=True)
        for key in ('subject','seed','initialization_sha256','batch_sha256'):
            if checkpoint[key] != info[key] or fit[key] != info[key]:
                raise ValueError(f'W200 {key} differs')
        if (device != screen['environment']['device'] or checkpoint['network'] != screen['base_td']['network']
                or fit['completed_updates'] != spec['training']['updates']
                or fit['data_fingerprint'] != common['fingerprints_by_length']['W200']
                or checkpoint['selected_step'] != fit['selected_step']):
            raise ValueError('Device, selection, network or training grid differs')
        for name in ('src/motion_decoding/models.py','src/ultra_speed_decoding/additional_models.py',
                     'src/ultra_speed_decoding/training.py','moe_round1.py'):
            source = ROOT/name if '/' in name else Path(__file__).with_name(name)
            if sha256(source) != screen['code'][name]:
                raise ValueError(f'W200 source changed: {name}')
        info['wrapper'] = check_wrapper(root,screen,spec,folder,result,subject,seed)
        with (folder/'selection_history.csv').open(encoding='utf-8-sig',newline='') as stream:
            history = list(csv.DictReader(stream))
        if [int(row['step']) for row in history] != list(range(50,5001,50)):
            raise ValueError('W200 evaluation schedule differs')
        best = min(history,key=lambda row:float(row['validation_mse_rad_s_squared']))
        if int(best['step']) != fit['selected_step']:
            raise ValueError('W200 selection differs')
        for row in history:
            expected = np.mean([float(row[f'validation_{s}_mse']) for s in SPEEDS])
            np.testing.assert_allclose(expected,float(row['validation_mse_rad_s_squared']),rtol=1e-7)
        for key in ('x_mean','x_scale','y_mean','y_scale'):
            torch.testing.assert_close(model.state_dict()[key], checkpoint['state_dict'][key], atol=0, rtol=0)
        model.load_state_dict(checkpoint['state_dict'])
        model.to(device)
        fresh = np.concatenate([window.infer(model, valid[s], device) for s in SPEEDS])
        merged = combine(valid)
        with np.load(folder/'validation_predictions.npz') as old:
            for key, reference in [('ik_tick','tick'), ('actual_rad_s','y'), ('trial_id','trial_id'),
                                   ('cycle_in_split','cycle_in_split'), ('speed_bin','speed_bin'),
                                   ('emg_end_index_in_effective_trial','emg_end_index_in_effective_trial')]:
                np.testing.assert_array_equal(old[key], merged[reference])
            info['max_abs_error'] = float(np.max(abs(fresh-old['predicted_rad_s'])))
        if not info['max_abs_error'] <= 1e-5:
            raise ValueError('W200 prediction mismatch')
        info.update(eligible=True, selected_step=fit['selected_step'], files=result['files'],
                    source=folder.relative_to(ROOT).as_posix())
    except (OSError, ValueError, KeyError, RuntimeError, AssertionError) as exc:
        info['reason'] = str(exc)
    return info
