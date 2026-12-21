"""Zero-penalty regression and a CNN without recurrence for the ULTra study."""
from datetime import datetime
from pathlib import Path
import platform
import sys
from zoneinfo import ZoneInfo

import numpy as np
import scipy
import torch
from torch import nn

from src.motion_decoding.models import fit_scaler, ridge_predict, trial_weights
from src.preprocessing.emg import sha256
from .additional_models import CONDITIONS, code_hashes as parent_hashes
from .additional_models import load_model_features as load_parent_features
from .data import ROOT, SPEEDS, configured_path, digest, read_json, verify_dataset, write_json
from .training import new_run, save_history, select_pools

MODELS = ('ols', 'cnn', 'cnn_expand', 'cnn_deep')


def code_hashes():
    return {**parent_hashes(), 'src/ultra_speed_decoding/control_models.py': sha256(Path(__file__))}


def validate_config(config):
    model, condition = config['model'], config['condition']
    if (config['schema'] != 1 or config['experiment'] != 'ultra_speed_hypotheses'
            or config['target_unit'] != 'rad/s' or model not in MODELS or condition not in CONDITIONS):
        raise ValueError('Invalid ULTra control model configuration')
    speeds = [condition] if condition in SPEEDS else list(SPEEDS)
    matched = condition.removeprefix('mixed_matched_') if condition.startswith('mixed_matched_') else None
    if config['training_speeds'] != speeds or config['matched_to'] != matched:
        raise ValueError('Condition and speed/matching scope disagree')
    train, net = config['training'], config['network']
    seeds = train['seeds']
    if not seeds or len(set(seeds)) != len(seeds) or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError('Expected unique nonnegative integer seeds')
    if model == 'ols':
        if (net or train.get('l2_penalty') != 0 or train.get('sample_weighting') != 'equal_total_weight_per_speed'
                or train.get('selection') != 'fixed_weighted_least_squares'):
            raise ValueError('OLS requires a fixed zero penalty and equal total weight per speed')
        return
    dimensions = ('sequence_length', 'fc_hidden') if model == 'cnn_deep' else (
        'sequence_length', 'conv_filters', 'kernel_time', 'fc_hidden')
    if (any(type(net[k]) is not int or net[k] < 1 for k in dimensions) or net['sequence_length'] != 20
            or not 0 <= net['dropout'] < 1 or not np.isfinite(net['target_scale_rad_s'])
            or net['target_scale_rad_s'] <= 0):
        raise ValueError('Invalid temporal CNN dimensions or scales')
    if model == 'cnn_deep':
        layers = [{'filters': filters, 'kernel_time': kernel, 'padding_time': padding}
                  for filters, kernel, padding in ((16, 5, 2), (32, 3, 1), (64, 3, 1))]
        if (net.get('conv_layers') != layers or net.get('pool_after_layer') != 2
                or net.get('pool_time') != 2 or net['fc_hidden'] != 32 or net['dropout'] != .1
                or any(k in net for k in ('conv_filters', 'kernel_time', 'expand_filters'))):
            raise ValueError('CNN-Deep requires the approved 16/32/64 temporal stack and flatten head')
    elif 'conv_layers' in net:
        raise ValueError('Only CNN-Deep accepts a temporal convolution schedule')
    if model == 'cnn_expand':
        if net['conv_filters'] != 32 or net.get('expand_filters') != 64:
            raise ValueError('CNN-Expand requires the 32/64/32 feature map schedule')
    elif 'expand_filters' in net:
        raise ValueError('Only CNN-Expand accepts an expansion layer')
    counts = ('updates', 'batch_size', 'validation_interval', 'threads')
    if (any(type(train[k]) is not int or train[k] < 1 for k in counts)
            or train['batch_size'] < len(speeds)
            or any(not np.isfinite(train[k]) or train[k] <= 0 for k in ('learning_rate', 'gradient_clip'))
            or train['selection'] != 'minimum_equal_speed_validation_mse'):
        raise ValueError('Invalid CNN training protocol')


def load_model_features(dataset_path, data, subject, speed, split, config):
    # OLS consumes the frozen whole-window features, CNN uses the CNN-LSTM subwindows.
    parent_model = 'ridge' if config['model'] == 'ols' else 'cnn_lstm'
    return load_parent_features(dataset_path, data, subject, speed, split, {**config, 'model': parent_model})


def _weighted_ols(x, y, groups):
    """Ridge data term at lambda=0, solved with SVD and an unpenalized intercept."""
    xm, xs, _ = fit_scaler(x)
    ym, ys, _ = fit_scaler(y)
    xx, yy = (x-xm)/xs, (y-ym)/ys
    weights = trial_weights(groups)
    wx, wy = weights@xx, weights@yy
    root_weight = np.sqrt(weights)[:, None]
    coef, _, rank, singular_values = np.linalg.lstsq(root_weight*(xx-wx), root_weight*(yy-wy), rcond=None)
    return {'x_mean': xm, 'x_scale': xs, 'y_mean': ym, 'y_scale': ys, 'coefficient': coef,
            'intercept': wy-wx@coef, 'regularization': np.asarray(0.),
            'rank': np.asarray(rank), 'singular_values': singular_values}


def _finite_mean(values):
    result = float(np.mean(list(values)))
    if not np.isfinite(result):
        raise ValueError('Nonfinite model diagnostic')
    return result


def _fit_ols(train, validation, config, seed, pools):
    speeds = config['training_speeds']
    x = np.concatenate([train[s]['x'][pools[s]] for s in speeds])
    y = np.concatenate([train[s]['y'][pools[s]] for s in speeds])[:, None]
    groups = np.concatenate([np.full(len(pools[s]), s) for s in speeds])
    fitted = _weighted_ols(x, y, groups)
    errors = {s: np.mean((ridge_predict(fitted, validation[s]['x'])[:, 0]-validation[s]['y'])**2) for s in speeds}
    train_mse = float(np.average((ridge_predict(fitted, x)[:, 0]-y[:, 0])**2, weights=trial_weights(groups)))
    score = _finite_mean(errors.values())
    history = {'seed': seed, 'lambda': 0, 'rank': int(fitted['rank']), 'training_mse_rad_s_squared': train_mse,
               'validation_mse_rad_s_squared': score, **{f'validation_{s}_mse': errors.get(s) for s in SPEEDS}}
    return {'selected_lambda': 0., 'validation_mse_rad_s_squared': score,
            'ols': {name: value.tolist() for name, value in fitted.items()}}, [history]


class SpeedCNN(nn.Module):
    """Temporal CNN with an optional middle expansion and a flatten head."""
    def __init__(self, mean, scale, config):
        super().__init__()
        steps = config['sequence_length']
        self.register_buffer('x_mean', torch.as_tensor(mean, dtype=torch.float32).reshape(1, 3, 2, 1).clone())
        self.register_buffer('x_scale', torch.as_tensor(scale, dtype=torch.float32).reshape(1, 3, 2, 1).clone())
        if 'conv_layers' in config:
            blocks, filters, final_steps = self._deep_frontend(config, steps)
        else:
            blocks, filters, final_steps = self._original_frontend(config, steps)
        self.convolutions = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(filters*2*final_steps, config['fc_hidden']),
                                  nn.ReLU(), nn.Dropout(config['dropout']), nn.Linear(config['fc_hidden'], 1))
        self.steps = steps
        self.target_scale = config['target_scale_rad_s']

    @staticmethod
    def _deep_frontend(config, steps):
        blocks = []
        incoming = 3
        for index, layer in enumerate(config['conv_layers'], start=1):
            filters = layer['filters']
            blocks.extend((nn.Conv2d(incoming, filters, (1, layer['kernel_time']),
                                     padding=(0, layer['padding_time'])),
                           nn.BatchNorm2d(filters), nn.ReLU()))
            if index == config['pool_after_layer']:
                pool = config['pool_time']
                blocks.append(nn.MaxPool2d((1, pool), stride=(1, pool)))
                steps //= pool
            incoming = filters
        return blocks, incoming, steps

    @staticmethod
    def _original_frontend(config, steps):
        filters, kernel = config['conv_filters'], config['kernel_time']
        left = (kernel-1)//2
        def convolution(incoming, outgoing):
            return [nn.ZeroPad2d((left, kernel-1-left, 0, 0)),
                    nn.Conv2d(incoming, outgoing, (1, kernel)), nn.ReLU()]

        blocks = convolution(3, filters) + [nn.MaxPool2d((1, 2))]
        middle = config.get('expand_filters')
        if middle is not None:
            blocks.extend(convolution(filters, middle))
        blocks.extend(convolution(filters if middle is None else middle, filters))
        blocks.append(nn.MaxPool2d((1, 2)))
        return blocks, filters, steps//4

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 2, self.steps):
            raise ValueError('Expected [batch, 3 features, 2 channels, 20 steps]')
        return self.head(self.convolutions((x-self.x_mean)/self.x_scale))[:, 0]*self.target_scale


def _fit_cnn(train, validation, config, seed, pools, device):
    budget, network = config['training'], config['network']
    torch.set_num_threads(budget['threads'])
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    speeds = config['training_speeds']
    parts = [train[s]['x'][pools[s]] for s in speeds]
    mean = np.mean([np.mean(x, axis=(0, 3)) for x in parts], axis=0)
    variance = np.mean([np.mean((x-mean[None, :, :, None])**2, axis=(0, 3)) for x in parts], axis=0)
    scale = np.where(variance > 1e-20, np.sqrt(variance), 1.)
    model = SpeedCNN(mean, scale, network).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=budget['learning_rate'])
    rng = np.random.default_rng(seed)
    def tensors(split):
        return {s: tuple(torch.as_tensor(split[s][k], dtype=torch.float32, device=device) for k in ('x', 'y'))
                for s in speeds}
    training, valid = tensors(train), tensors(validation)
    base, remainder = divmod(budget['batch_size'], len(speeds))
    history, best = [], None
    for step in range(1, budget['updates']+1):
        model.train()
        chunks = []
        for i, s in enumerate(speeds):
            size = base+((i-step) % len(speeds) < remainder)
            ix = torch.as_tensor(rng.choice(pools[s], size=size, replace=True), device=device)
            x, y = training[s]
            chunks.append((x[ix], y[ix]))
        x, y = (torch.cat(values) for values in zip(*chunks))
        optimizer.zero_grad(set_to_none=True)
        loss = (((model(x)-y)/model.target_scale)**2).mean()
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite training loss at update {step}')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), budget['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
        if step % budget['validation_interval'] and step != budget['updates']:
            continue
        model.eval()
        with torch.no_grad():
            errors = {s: ((model(x)-y)**2).mean().item() for s, (x, y) in valid.items()}
            train_errors = []
            for s, (x, y) in training.items():
                indices = torch.as_tensor(pools[s], device=device)
                train_errors.append(torch.cat([(model(x[ix])-y[ix])**2 for ix in indices.split(256)]).mean().item())
        score = _finite_mean(errors.values())
        history.append({'seed': seed, 'step': step, 'training_mse_rad_s_squared': _finite_mean(train_errors),
                        'validation_mse_rad_s_squared': score, **{f'validation_{s}_mse': errors.get(s) for s in SPEEDS}})
        if best is None or score < best['validation_mse_rad_s_squared']:
            best = {'selected_step': step, 'completed_updates': budget['updates'],
                    'validation_mse_rad_s_squared': score,
                    'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    return best, history


def predict(saved, features):
    if saved['target_unit'] != 'rad/s':
        raise ValueError('Expected rad/s checkpoint')
    if saved['model'] == 'ols':
        return ridge_predict({k: np.asarray(v) for k, v in saved['ols'].items()}, features)[:, 0]
    state = saved['state_dict']
    model = SpeedCNN(state['x_mean'], state['x_scale'], saved['network'])
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        return torch.cat([model(chunk) for chunk in torch.as_tensor(features, dtype=torch.float32).split(256)]).numpy()


def train_subject(config_path, dataset_path, subject, device='cpu', seeds=None, updates=None, pilot=False, output=None):
    config_path, dataset_path = Path(config_path).resolve(), Path(dataset_path).resolve()
    config = read_json(config_path)
    name = config['model']
    if (seeds is not None or updates is not None) and not pilot:
        raise ValueError('Budget/seed overrides require --pilot')
    if seeds is not None:
        config['training']['seeds'] = seeds
    if updates is not None:
        if name == 'ols':
            raise ValueError('OLS has no gradient update budget')
        config['training']['updates'] = updates
    validate_config(config)
    device = 'cpu' if name == 'ols' else device
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable')
    data = verify_dataset(dataset_path)
    if subject not in data['subjects'] or subject in data['excluded_subjects'] or data['config'] != read_json(configured_path(config['dataset_config'])):
        raise ValueError('Subject or data protocol differs from the frozen dataset')
    train, validation = ({s: load_model_features(dataset_path, data, subject, s, split, config)
                          for s in config['training_speeds']} for split in ('train', 'validation'))
    root = Path(output).resolve() if output else configured_path(config['output'])
    if pilot and output is None:
        root = ROOT/'outputs/ULTra-MoCap/speed_decoding/experiments/cli_overrides'/f"pilot_{config['condition']}"/name
    run = new_run(root, f'velocity_rad_s_{subject}')
    manifest = {'schema': 1, 'status': 'training', 'pilot': pilot, 'subject': subject, 'condition': config['condition'],
                'target_unit': 'rad/s', 'config': config, 'config_path': str(config_path), 'device': device,
                'started_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), 'timezone': 'Asia/Shanghai',
                'source_config_sha256': sha256(config_path), 'effective_config_digest': digest(config),
                'dataset_manifest': str(dataset_path), 'dataset_manifest_sha256': sha256(dataset_path),
                'dataset_fingerprint': data['fingerprint'], 'code_sha256': code_hashes(), 'command': [sys.executable, *sys.argv],
                'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                             'scipy': scipy.__version__, 'torch': str(torch.__version__)},
                'scope': data['scope'][subject], 'speed_bins': data['speed_bins'][subject],
                'completed_seeds': [], 'test_evaluated': False}
    write_json(run/'manifest.json', manifest)
    selected, history = [], []
    try:
        write_json(run/'config.json', config)
        for seed in config['training']['seeds']:
            pools = select_pools(train, config, seed)
            result, rows = (_fit_ols(train, validation, config, seed, pools) if name == 'ols'
                            else _fit_cnn(train, validation, config, seed, pools, device))
            selected.append({**result, 'seed': seed, 'model': name, 'target_unit': 'rad/s', 'network': config['network'],
                             'pools': {s: ix.tolist() for s, ix in pools.items()}})
            history.extend(rows)
            manifest['completed_seeds'].append(seed)
            print(f"{subject}/{config['condition']}/{name} seed={seed} validation RMSE="
                  f"{np.sqrt(result['validation_mse_rad_s_squared']):.4f} rad/s", flush=True)
        torch.save({'schema': 1, 'subject': subject, 'target_unit': 'rad/s', 'config': config,
                    'dataset_fingerprint': data['fingerprint'], 'code_sha256': manifest['code_sha256'],
                    'models': selected}, run/'model.pt')
        save_history(run/'selection_history.csv', history)
        (run/'REPORT.md').write_text(f"# {subject} / {config['condition']} / {name}\n\n"
                                    '训练及验证完成，统一测试评价待执行。\n', encoding='utf-8')
        manifest.update(status='trained_pending_evaluation', model_sha256=sha256(run/'model.pt'),
                        history_sha256=sha256(run/'selection_history.csv'))
    except BaseException:
        manifest['status'] = 'failed'
        raise
    finally:
        write_json(run/'manifest.json', manifest)
    print(f'Trained (test pending): {run}', flush=True)
    return run
