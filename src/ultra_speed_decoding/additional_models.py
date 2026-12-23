"""Ridge, CNN-LSTM and the training protocol shared with the ULTra controls."""
import os
from datetime import datetime
from pathlib import Path
import platform
import sys
from zoneinfo import ZoneInfo

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import scipy
from scipy.signal import butter, sosfiltfilt
import torch

from src.motion_decoding.features import extract_amplitude_features
from src.motion_decoding.models import FeatureCNNLSTM, ridge_fit, ridge_predict
from src.preprocessing.emg import sha256
from src.preprocessing.ultra_emg import read_emg
from .data import ROOT, SPEEDS, configured_path, digest, load_features, read_json, verify_dataset, write_json
from .training import new_run, save_history, select_pools, training_code_hashes

MODELS = ('ridge', 'cnn_lstm')
CONDITIONS = (*SPEEDS, 'mixed', *(f'mixed_matched_{s}' for s in SPEEDS))


def code_hashes():
    return {**training_code_hashes(), **{
        p: sha256(ROOT/p) for p in ('src/ultra_speed_decoding/additional_models.py',
                                    'src/motion_decoding/models.py')}}


def _validate_protocol(config, models):
    model, condition = config['model'], config['condition']
    if (config['schema'] != 1 or config['experiment'] != 'ultra_speed_hypotheses'
            or model not in models or condition not in CONDITIONS or config['target_unit'] != 'rad/s'):
        raise ValueError('Invalid ULTra model, condition or target unit')
    speeds = [condition] if condition in SPEEDS else list(SPEEDS)
    matched = condition.removeprefix('mixed_matched_') if condition.startswith('mixed_matched_') else None
    if config['training_speeds'] != speeds or config['matched_to'] != matched:
        raise ValueError('Condition and speed/matching scope disagree')
    train = config['training']
    seeds = train['seeds']
    if not seeds or len(set(seeds)) != len(seeds) or any(type(x) is not int or not 0 <= x < 2**32 for x in seeds):
        raise ValueError('Expected unique integer seeds')
    if model != 'ols' and train['selection'] != 'minimum_equal_speed_validation_mse':
        raise ValueError('Unsupported validation selection')
    if model not in ('ridge', 'ols'):
        counts = ('updates', 'batch_size', 'validation_interval', 'threads')
        if (any(type(train[k]) is not int or train[k] < 1 for k in counts)
                or train['batch_size'] < len(speeds)
                or any(not np.isfinite(train[k]) or train[k] <= 0 for k in ('learning_rate', 'gradient_clip'))):
            raise ValueError('Invalid CNN training protocol')
    return model, train, config['network']


def validate_config(config):
    model, train, network = _validate_protocol(config, MODELS)
    if model == 'ridge':
        penalties = train['lambdas']
        if network or not penalties or not np.isfinite(penalties).all() or min(penalties) <= 0 or sorted(set(penalties)) != penalties:
            raise ValueError('Ridge requires an ascending grid of unique positive penalties')
        return
    integers = ('sequence_length', 'conv_filters', 'kernel_time', 'lstm_layers', 'lstm_hidden', 'fc_hidden')
    if any(type(network[k]) is not int or network[k] < 1 for k in integers) or network['sequence_length'] != 20:
        raise ValueError('Invalid CNN-LSTM network or subwindow count')
    if not 0 <= network['dropout'] < 1 or not np.isfinite(network['target_scale_rad_s']) or network['target_scale_rad_s'] <= 0:
        raise ValueError('Invalid CNN-LSTM dropout or target scale')


def load_model_features(dataset_path, dataset, subject, speed, split, config):
    trial = load_features(dataset_path, dataset, subject, speed, split)
    if config['model'] in ('ridge', 'ols'):
        return trial
    scope = dataset['scope'][subject][speed]
    segment = scope['splits'][split]
    source = f"{subject}/Elbow Flexion/EMG/{scope['trial']}.csv"
    path = Path(dataset['data_root'])/source
    if sha256(path) != dataset['source_hashes'][source]:
        raise ValueError(f'Raw EMG changed: {path}')
    ds = dataset['config']
    fs = ds['sample_rate_hz']
    per_frame = fs//ds['kinematic_rate_hz']
    clock, elapsed, emg = read_emg(path, {'samples_per_frame': per_frame, 'sample_rate_hz': fs})
    time = elapsed+(clock[0, 0]-1)/ds['kinematic_rate_hz']+clock[0, 1]/fs
    record = scope['effective_range']
    start, stop = record['emg_start_row']-1, record['emg_end_row']
    time, emg = time[start:stop], emg[start:stop, :2]
    inside = (time >= segment['start_time']-1e-8) & (time < segment['stop_time_exclusive']-1e-8)
    time, emg = time[inside], emg[inside]
    if len(emg) != segment['emg_segment_samples']:
        raise ValueError(f'CNN-LSTM split differs from frozen split: {subject}/{speed}/{split}')
    sos = butter(ds['bandpass_order'], ds['bandpass_hz'], fs=fs, btype='bandpass', output='sos')
    signal = sosfiltfilt(sos, emg*1e6, axis=0)
    window = round(ds['window_ms']*fs/1000)
    steps = config['network']['sequence_length']
    subwindow = window//steps
    ends = np.searchsorted(time, trial['time']-1e-8)
    starts = ends-window
    if (window % steps or np.any(starts < 0) or np.any(ends >= len(time))
            or not np.allclose(time[ends], trial['time'], rtol=0, atol=1e-8)):
        raise ValueError('CNN-LSTM windows do not align to frozen target times')
    # Cross-check the recomputed signal against the frozen whole-window features.
    np.testing.assert_allclose(extract_amplitude_features(signal, starts, window), trial['x'], rtol=1e-9, atol=1e-8)
    offsets = np.arange(steps)*subwindow
    sliced = extract_amplitude_features(signal, (starts[:, None]+offsets).ravel(), subwindow)
    return {**trial, 'x': sliced.reshape(-1, steps, 3, 2).transpose(0, 2, 3, 1)}


def _finite_mean(values):
    result = float(np.mean(list(values)))
    if not np.isfinite(result):
        raise ValueError('Nonfinite validation loss')
    return result


def _linear_samples(train, pools, speeds):
    x = np.concatenate([train[s]['x'][pools[s]] for s in speeds])
    y = np.concatenate([train[s]['y'][pools[s]] for s in speeds])[:, None]
    groups = np.concatenate([np.full(len(pools[s]), s) for s in speeds])
    return x, y, groups


def _ridge(train, validation, pools, config, seed):
    speeds = config['training_speeds']
    x, y, groups = _linear_samples(train, pools, speeds)
    history, best = [], None
    for penalty in config['training']['lambdas']:
        model = ridge_fit(x, y, groups, penalty)
        errors = {s: float(np.mean((ridge_predict(model, validation[s]['x'])[:, 0]-validation[s]['y'])**2))
                  for s in speeds}
        score = _finite_mean(errors.values())
        history.append({'seed': seed, 'lambda': penalty, 'validation_mse_rad_s_squared': score,
                        **{f'validation_{s}_mse': errors.get(s) for s in SPEEDS}})
        if best is None or score < best['validation_mse_rad_s_squared']:
            best = {'selected_lambda': penalty, 'validation_mse_rad_s_squared': score,
                    'ridge': {k: v.tolist() for k, v in model.items()}}
    return best, history


def _network(mean, scale, options):
    settings = {k: v for k, v in options.items() if k != 'target_scale_rad_s'}
    return FeatureCNNLSTM(mean, scale, [0.], [options['target_scale_rad_s']],
                          channels=2, feature_count=3, **settings)


def _cnn(train, validation, pools, config, seed, device, *, factory=_network):
    """Fit a scalar CNN or CNN-LSTM on the same speed-balanced sequence batches."""
    budget, options = config['training'], config['network']
    torch.set_num_threads(budget['threads'])
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    speeds = config['training_speeds']
    axes = (0, 3)
    mean = np.mean([np.mean(train[s]['x'][pools[s]], axis=axes) for s in speeds], axis=0)
    variance = np.mean([np.mean((train[s]['x'][pools[s]]-mean[None, :, :, None])**2, axis=axes)
                        for s in speeds], axis=0)
    scale = np.where(variance > 1e-20, np.sqrt(variance), 1.)
    model = factory(mean.ravel(), scale.ravel(), options).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=budget['learning_rate'])
    rng = np.random.default_rng(seed)
    def tensors(trials):
        return {s: tuple(torch.as_tensor(trials[s][k], dtype=torch.float32, device=device) for k in ('x', 'y'))
                for s in speeds}
    training, valid = tensors(train), tensors(validation)
    base, remainder = divmod(budget['batch_size'], len(speeds))
    history, best = [], None
    for step in range(1, budget['updates']+1):
        model.train()
        batches = []
        for i, s in enumerate(speeds):
            size = base + ((i-step) % len(speeds) < remainder)
            ix = torch.as_tensor(rng.choice(pools[s], size=size, replace=True), device=device)
            x, y = training[s]
            batches.append((x[ix], y[ix]))
        optimizer.zero_grad(set_to_none=True)
        x, y = (torch.cat(parts) for parts in zip(*batches))
        loss = (((model(x).reshape(-1)-y)/options['target_scale_rad_s'])**2).mean()
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite training loss at update {step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), budget['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
        if step % budget['validation_interval'] and step != budget['updates']:
            continue
        model.eval()
        with torch.no_grad():
            errors = {s: ((model(x).reshape(-1)-y)**2).mean().item() for s, (x, y) in valid.items()}
            train_errors = []
            for s, (x, y) in training.items():
                ix = torch.as_tensor(pools[s], device=device)
                train_errors.append(torch.cat([(model(x[k]).reshape(-1)-y[k])**2 for k in ix.split(256)]).mean().item())
        score = _finite_mean(errors.values())
        history.append({'seed': seed, 'step': step, 'training_mse_rad_s_squared': _finite_mean(train_errors),
                        'validation_mse_rad_s_squared': score, **{f'validation_{s}_mse': errors.get(s) for s in SPEEDS}})
        if best is None or score < best['validation_mse_rad_s_squared']:
            best = {'selected_step': step, 'validation_mse_rad_s_squared': score, 'completed_updates': budget['updates'],
                    'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    return best, history


def predict(saved, features, *, factory=_network):
    """Produce rad/s from an extended study checkpoint."""
    if saved['target_unit'] != 'rad/s':
        raise ValueError('Expected rad/s checkpoint')
    if saved['model'] in ('ridge', 'ols'):
        return ridge_predict({k: np.asarray(v) for k, v in saved[saved['model']].items()}, features)[:, 0]
    state = saved['state_dict']
    model = factory(state['x_mean'], state['x_scale'], saved['network'])
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        return torch.cat([model(chunk).reshape(-1) for chunk in torch.as_tensor(features, dtype=torch.float32).split(256)]).numpy()


def train_subject(config_path, dataset_path, subject, device='cpu', seeds=None, updates=None, pilot=False, output=None):
    return _train_subject(config_path, dataset_path, subject, device, seeds, updates, pilot, output,
                          validate=validate_config, sources=code_hashes, fit_linear=_ridge, factory=_network)


def _train_subject(config_path, dataset_path, subject, device, seeds, updates, pilot, output, *,
                   validate, sources, fit_linear, factory):
    config_path, dataset_path = Path(config_path).resolve(), Path(dataset_path).resolve()
    config = read_json(config_path)
    model = config['model']
    linear = model in ('ridge', 'ols')
    if (seeds is not None or updates is not None) and not pilot:
        raise ValueError('Budget/seed overrides require --pilot')
    if seeds is not None:
        config['training']['seeds'] = seeds
    if updates is not None:
        if linear:
            raise ValueError(f'{model} has no gradient update budget')
        config['training']['updates'] = updates
    validate(config)
    device = 'cpu' if linear else device
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    data = verify_dataset(dataset_path)
    if subject not in data['subjects'] or subject in data['excluded_subjects'] or data['config'] != read_json(configured_path(config['dataset_config'])):
        raise ValueError('Subject or data protocol differs from the frozen dataset')
    train, validation = ({s: load_model_features(dataset_path, data, subject, s, split, config)
                          for s in config['training_speeds']} for split in ('train', 'validation'))
    selected, history = [], []
    root = Path(output).resolve() if output else configured_path(config['output'])
    if pilot and output is None:
        root = ROOT/'outputs/ULTra-MoCap/speed_decoding/experiments/cli_overrides'/f"pilot_{config['condition']}"/model
    run = new_run(root, f'velocity_rad_s_{subject}')
    manifest = {'schema': 1, 'status': 'training', 'pilot': pilot, 'subject': subject,
                'condition': config['condition'], 'target_unit': 'rad/s',
                'started_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), 'timezone': 'Asia/Shanghai',
                'config': config, 'config_path': str(config_path), 'source_config_sha256': sha256(config_path),
                'effective_config_digest': digest(config), 'dataset_manifest': str(dataset_path),
                'dataset_manifest_sha256': sha256(dataset_path), 'dataset_fingerprint': data['fingerprint'],
                'code_sha256': sources(), 'command': [sys.executable, *sys.argv], 'device': device,
                'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                             'scipy': scipy.__version__, 'torch': str(torch.__version__)},
                'scope': data['scope'][subject], 'speed_bins': data['speed_bins'][subject],
                'completed_seeds': [], 'test_evaluated': False}
    write_json(run/'manifest.json', manifest)
    try:
        write_json(run/'config.json', config)
        for seed in config['training']['seeds']:
            pools = select_pools(train, config, seed)
            result, rows = (fit_linear(train, validation, pools=pools, config=config, seed=seed) if linear
                            else _cnn(train, validation, pools, config, seed, device, factory=factory))
            selected.append({**result, 'seed': seed, 'model': model, 'target_unit': 'rad/s',
                             'network': config['network'], 'pools': {s: ix.tolist() for s, ix in pools.items()}})
            history.extend(rows)
            manifest['completed_seeds'].append(seed)
            print(f"{subject}/{config['condition']}/{model} seed={seed} validation RMSE="
                  f"{np.sqrt(result['validation_mse_rad_s_squared']):.4f} rad/s", flush=True)
        torch.save({'schema': 1, 'subject': subject, 'target_unit': 'rad/s', 'config': config,
                    'dataset_fingerprint': data['fingerprint'], 'code_sha256': manifest['code_sha256'],
                    'models': selected}, run/'model.pt')
        save_history(run/'selection_history.csv', history)
        (run/'REPORT.md').write_text(f"# {subject} / {config['condition']} / {model}\n\n"
            f"已完成 {len(selected)} 个种子。目标为 rad/s，当前结果来自训练与验证集，统一测试评价待执行。\n",
            encoding='utf-8')
        manifest.update(status='trained_pending_evaluation', model_sha256=sha256(run/'model.pt'),
                        history_sha256=sha256(run/'selection_history.csv'))
    except BaseException:
        manifest['status'] = 'failed'
        raise
    finally:
        write_json(run/'manifest.json', manifest)
    print(f'Trained (test pending): {run}', flush=True)
    return run
