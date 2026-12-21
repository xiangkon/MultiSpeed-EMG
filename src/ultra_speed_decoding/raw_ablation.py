"""Paired TD and waveform runs on the frozen ULTra velocity windows."""
import csv
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from src.motion_decoding.features import FEATURES, extract_amplitude_features, extract_features
from src.motion_decoding.models import FeatureCNNLSTM
from src.preprocessing.emg import sha256
from src.preprocessing.ultra_emg import read_emg
from .additional_models import _cnn, code_hashes, validate_config
from .data import ROOT, SPEEDS, configured_path, load_features, read_json, verify_dataset
from .evaluation import BINS, speed_bin
from .speed_conditioned import SpeedConditionedCNNLSTM, speed_labels
from .training import select_pools

import torch


def preflight(path):
    spec = read_json(path)
    baseline_path = configured_path(spec['baseline_study'])
    candidate = spec.get('candidate', 'Raw')
    conditions = (*SPEEDS, 'mixed')
    expected_training = ('mixed',) if candidate == 'SC' else conditions
    if (spec['schema'] != 1 or tuple(spec['conditions']) != expected_training
            or spec['statistics']['alternative'] != 'greater'):
        raise ValueError('Unexpected study scope or test alternative')
    models = spec['models']
    td = {'features_per_muscle': 3, 'scaler': 'baseline_feature_by_muscle'}
    if candidate not in ('Raw', 'TD6', 'SC') or set(models) != {'TD', candidate} or models['TD'] != td:
        raise ValueError('Invalid input representation configuration')
    if candidate == 'Raw':
        if (models['Raw'] != {'features_per_muscle': 20, 'scaler': 'training_only_per_muscle_equal_speed'}
                or not 0 < spec['raw_variance_floor_uv2'] < 1):
            raise ValueError('Invalid waveform model or variance floor')
    elif candidate == 'TD6':
        td6 = models['TD6']
        threshold = td6['wamp_threshold_uv']
        if (td6['features_per_muscle'] != len(FEATURES) or tuple(td6['feature_order']) != FEATURES
                or td6['scaler'] != td['scaler'] or td6['dld_floor_uv'] != 1e-12
                or not np.isfinite(threshold) or threshold <= 0):
            raise ValueError('Invalid six-feature model or WAMP threshold')
    elif models['SC'] != {**td, 'condition_source': 'trial_speed', 'one_hot_order': list(SPEEDS),
                          'conditioning': 'after_lstm_dropout'}:
        raise ValueError('Invalid SC trial-speed conditioning configuration')
    dataset_path, data, configs = baseline_context(baseline_path)
    return spec, baseline_path, dataset_path, data, configs


def baseline_context(baseline_path):
    baseline = read_json(baseline_path)
    dataset_path = Path(baseline['dataset_manifest'])
    if (baseline['status'] != 'evaluated' or baseline['pilot'] or baseline['spec']['model'] != 'cnn_lstm'
            or sha256(dataset_path) != baseline['dataset_manifest_sha256']):
        raise ValueError('Expected evaluated CNN-LSTM and its original dataset manifest')
    data = verify_dataset(dataset_path, check_files=True)
    if (data['fingerprint'] != baseline['dataset_fingerprint']
            or data['subjects'] != baseline['spec']['subjects']
            or len(data['subjects']) != 11 or {'P01', 'P05'} & set(data['subjects'])):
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
    for subject in data['subjects']:
        for condition in conditions:
            job = baseline['jobs'][f'{subject}/{condition}']
            run = Path(job['run'])
            meta = read_json(run/'manifest.json')
            if (meta['status'] != 'evaluated' or meta['config'] != configs[condition]
                    or meta['dataset_fingerprint'] != data['fingerprint']
                    or meta['code_sha256'] != code_hashes()
                    or meta['completed_seeds'] != list(range(5))
                    or sha256(run/'model.pt') != job['model_sha256']
                    or sha256(run/'test_predictions.csv') != meta['evaluation_files']['test_predictions.csv']):
                raise ValueError(f'Frozen TD job mismatch: {subject}/{condition}')
    return dataset_path, data, configs


def historical_predictions(baseline_path, dataset_path, data, configs):
    baseline = read_json(baseline_path)
    outputs = {}
    for subject in data['subjects']:
        trials = {s: load_features(dataset_path, data, subject, s, 'test') for s in SPEEDS}
        thresholds = data['speed_bins'][subject]
        for condition, config in configs.items():
            run = Path(baseline['jobs'][f'{subject}/{condition}']['run'])
            path = run/'test_predictions.csv'
            expected = read_json(run/'manifest.json')['evaluation_files'][path.name]
            if sha256(path) != expected:
                raise ValueError(f'Historical TD predictions changed: {path}')
            rows = {}
            with path.open(encoding='utf-8-sig', newline='') as stream:
                for row in csv.DictReader(stream):
                    if row['subject'] != subject or row['condition'] != condition:
                        raise ValueError(f'Unexpected historical TD subject or condition: {path}')
                    rows.setdefault((int(row['seed']), row['test_speed']), []).append(row)
            seeds = config['training']['seeds']
            if set(rows) != {(seed, speed) for seed in seeds for speed in SPEEDS}:
                raise ValueError(f'Incomplete historical TD seeds or trials: {path}')
            for (seed, speed), entries in rows.items():
                trial = trials[speed]
                times = np.array([float(r['time_seconds']) for r in entries])
                labels = np.array([float(r['actual_rad_s']) for r in entries])
                predicted = np.array([float(r['predicted_rad_s']) for r in entries])
                bins = np.asarray(BINS)[speed_bin(trial['y'], thresholds)]
                if (times.shape != trial['time'].shape
                        or not np.allclose(times, trial['time'], rtol=0, atol=1e-9)
                        or not np.allclose(labels, trial['y'], rtol=0, atol=1e-9)
                        or not np.array_equal([r['speed_bin'] for r in entries], bins)
                        or not np.isfinite(predicted).all()):
                    raise ValueError(f'Historical TD windows or predictions differ: {path}/{seed}/{speed}')
                outputs[subject, condition, seed, speed] = predicted
    return outputs


def block_waveform(windows, steps=20):
    """Return [window, sample within block, muscle, block]."""
    return windows.reshape(len(windows), steps, -1, 2).transpose(0, 2, 3, 1)


def load_trial_inputs(dataset_path, dataset, subject, speed, splits, td6=None, conditioned=False):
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
    subwindow = window//20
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
        offsets = np.arange(20)*subwindow
        td = extract_amplitude_features(signal, (starts[:, None]+offsets).ravel(), subwindow)
        result[split] = {**trial, 'TD': td.reshape(-1, 20, 3, 2).transpose(0, 2, 3, 1)}
        if conditioned:
            result[split]['SC'] = result[split]['TD']
        elif td6 is None:
            result[split]['Raw'] = block_waveform(signal[starts[:, None]+np.arange(window)])
        else:
            features = extract_features(signal, (starts[:, None]+offsets).ravel(), subwindow,
                                        [td6['wamp_threshold_uv']]*2, td6['dld_floor_uv'])
            np.testing.assert_allclose(features[:, :6], td, rtol=1e-9, atol=1e-8)
            result[split]['TD6'] = features.reshape(-1, 20, len(FEATURES), 2).transpose(0, 2, 3, 1)
    return result


def network(mean, scale, options, feature_count, conditioned=False):
    settings = {k: v for k, v in options.items() if k != 'target_scale_rad_s'}
    model_type = SpeedConditionedCNNLSTM if conditioned else FeatureCNNLSTM
    return model_type(mean, scale, [0.], [options['target_scale_rad_s']],
                      channels=2, feature_count=feature_count, **settings)


def raw_scaler(train, pools, variance_floor):
    values = [train[s]['x'][indices] for s, indices in pools.items()]
    mean = np.mean([x.mean(axis=(0, 1, 3)) for x in values], axis=0)
    variance = np.mean([((x-mean[None, None, :, None])**2).mean(axis=(0, 1, 3))
                        for x in values], axis=0)
    return mean, np.where(variance > variance_floor, np.sqrt(variance), 1.)


def fit_candidate(train, validation, pools, config, seed, device, variance_floor, representation):
    budget, options = config['training'], config['network']
    torch.set_num_threads(budget['threads'])
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    speeds = config['training_speeds']
    feature_count = train[speeds[0]]['x'].shape[1]
    if representation == 'Raw':
        mean, scale = raw_scaler(train, pools, variance_floor)
        mean, scale = np.tile(mean, feature_count), np.tile(scale, feature_count)
    else:
        axes = (0, 3)
        mean = np.mean([np.mean(train[s]['x'][pools[s]], axis=axes) for s in speeds], axis=0)
        variance = np.mean([np.mean((train[s]['x'][pools[s]]-mean[None, :, :, None])**2, axis=axes)
                            for s in speeds], axis=0)
        mean, scale = mean.ravel(), np.where(variance > 1e-20, np.sqrt(variance), 1.).ravel()
    conditioned = representation == 'SC'
    model = network(mean, scale, options, feature_count, conditioned).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=budget['learning_rate'])
    rng = np.random.default_rng(seed)

    def tensors(trials):
        tensors_by_speed = {}
        for speed in speeds:
            x, y = (torch.as_tensor(trials[speed][k], dtype=torch.float32, device=device)
                    for k in ('x', 'y'))
            labels = (speed_labels(speed, x),) if conditioned else ()
            tensors_by_speed[speed] = (x, y, *labels)
        return tensors_by_speed

    training, valid = tensors(train), tensors(validation)
    base, remainder = divmod(budget['batch_size'], len(speeds))
    best, history = None, []
    for step in range(1, budget['updates']+1):
        model.train()
        batches = []
        for i, speed in enumerate(speeds):
            size = base + ((i-step) % len(speeds) < remainder)
            ix = torch.as_tensor(rng.choice(pools[speed], size=size, replace=True), device=device)
            batches.append(tuple(values[ix] for values in training[speed]))
        optimizer.zero_grad(set_to_none=True)
        x, y, *labels = (torch.cat(parts) for parts in zip(*batches))
        loss = (((model(x, *labels)[:, 0]-y)/options['target_scale_rad_s'])**2).mean()
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite {representation} training loss at update {step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), budget['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
        if step % budget['validation_interval'] and step != budget['updates']:
            continue
        model.eval()
        with torch.inference_mode():
            errors = {s: ((model(x, *labels)[:, 0]-y)**2).mean().item()
                      for s, (x, y, *labels) in valid.items()}
            train_errors = []
            for s, (x, y, *labels) in training.items():
                indices = torch.as_tensor(pools[s], device=device)
                train_errors.append(torch.cat([(model(x[k], *(label[k] for label in labels))[:, 0]-y[k])**2
                                               for k in indices.split(256)]).mean().item())
        score = float(np.mean(list(errors.values())))
        if not np.isfinite([score, *train_errors]).all():
            raise ValueError(f'Nonfinite {representation} evaluation loss at update {step}')
        history.append({'seed': seed, 'step': step, 'training_mse_rad_s_squared': float(np.mean(train_errors)),
                        'validation_mse_rad_s_squared': score,
                        **{f'validation_{s}_mse': errors.get(s) for s in SPEEDS}})
        if best is None or score < best['validation_mse_rad_s_squared']:
            best = {'selected_step': step, 'validation_mse_rad_s_squared': score,
                    'completed_updates': budget['updates'],
                    'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    return best, history


def fit(inputs, condition, representation, config, seeds, device, variance_floor):
    speeds = config['training_speeds']
    train, valid = ({s: {'x': inputs[s][split][representation], 'y': inputs[s][split]['y']}
                     for s in speeds} for split in ('train', 'validation'))
    entries, history = [], []
    for seed in seeds:
        pools = select_pools(train, config, seed)
        if representation == 'TD':
            result, rows = _cnn(train, valid, pools, config, seed, device)
        else:
            result, rows = fit_candidate(train, valid, pools, config, seed, device, variance_floor, representation)
        entries.append({**result, 'seed': seed})
        history.extend({'condition': condition, 'model': representation, **row,
                        'selected_step': result['selected_step']} for row in rows)
    return entries, history


def predict(entry, values, options, trial_speed=None):
    state = entry['state_dict']
    conditioned = trial_speed is not None
    model = network(state['x_mean'], state['x_scale'], options, values.shape[1], conditioned)
    model.load_state_dict(state)
    model.eval()
    with torch.inference_mode():
        outputs = []
        for chunk in torch.as_tensor(values, dtype=torch.float32).split(256):
            labels = (speed_labels(trial_speed, chunk),) if conditioned else ()
            outputs.append(model(chunk, *labels)[:, 0])
        return torch.cat(outputs).numpy()


def model_summary(options, candidate='Raw', feature_count=20):
    windows = np.arange(800).reshape(1, 400, 2)
    raw = block_waveform(windows)
    np.testing.assert_array_equal(raw.transpose(0, 3, 1, 2).reshape(windows.shape), windows)
    np.testing.assert_array_equal(raw.transpose(0, 3, 2, 1).reshape(1, 20, 40)[0, 0],
                                  np.r_[windows[0, :20, 0], windows[0, :20, 1]])
    rows, shapes = [], {}
    for name, size in [('TD', 3), (candidate, feature_count)]:
        conditioned = name == 'SC'
        model = network(np.zeros(size*2), np.ones(size*2), options, size, conditioned).eval()
        calls = {'input': (1, size, 2, 20)}

        def hook(layer):
            def capture(_, __, output):
                shape = tuple((output[0] if isinstance(output, tuple) else output).shape)
                calls[layer] = shape
            return capture

        for layer, part in model.named_children():
            if layer == 'pool':
                def capture_pool(_, __, output):
                    key = 'pool_2' if 'pool_1' in calls else 'pool_1'
                    calls[key] = tuple(output.shape)
                part.register_forward_hook(capture_pool)
            else:
                part.register_forward_hook(hook(layer))
        with torch.inference_mode():
            x = torch.zeros(calls['input'])
            if conditioned:
                labels = speed_labels('slow', x)
                model(x, labels)
                calls['speed_label'] = tuple(labels.shape)
                calls['regression_input'] = (1, model.hidden.in_features)
            else:
                model(x)
        shapes[name] = {k: v for k, v in calls.items() if k not in ('input', 'speed_label', 'regression_input')}
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        rows.extend(dict(model=name, layer=k, shape=str(v), trainable_parameters=count)
                    for k, v in calls.items())
    if shapes['TD'] != shapes[candidate]:
        raise ValueError('Model shapes diverge after first convolution')
    return rows
