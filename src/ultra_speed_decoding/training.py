"""Fixed-update MLP training. Test feature archives are never opened here."""
import csv
from datetime import datetime
import os
from pathlib import Path
import platform
import subprocess
import sys
from zoneinfo import ZoneInfo

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import scipy
import torch
from torch import nn

from src.preprocessing.emg import sha256
from .data import (ROOT, SPEEDS, configured_path, data_code_hashes, digest, load_features,
                   read_json, verify_dataset, write_json)


def training_code_hashes():
    return {**data_code_hashes(), 'src/ultra_speed_decoding/training.py': sha256(Path(__file__))}


def new_run(root, identifier):
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
    base = f'{identifier}_{stamp}'
    for index in range(10000):
        path = Path(root) / (base if index == 0 else f'{base}_{index:03d}')
        try:
            path.mkdir(parents=True, exist_ok=False)
            return path
        except FileExistsError:
            continue
    raise RuntimeError('Could not reserve a unique run directory')


def validate_training_config(config):
    if (config.get('schema') != 1 or config.get('experiment') != 'ultra_speed_hypotheses'
            or config.get('model') != 'mlp' or config.get('target_unit') != 'rad/s'):
        raise ValueError('Expected an ULTra speed MLP config')
    condition = config['condition']
    expected = [condition] if condition in SPEEDS else list(SPEEDS)
    if condition not in (*SPEEDS, 'mixed', *(f'mixed_matched_{s}' for s in SPEEDS)):
        raise ValueError('Unknown training condition')
    matched = condition.removeprefix('mixed_matched_') if condition.startswith('mixed_matched_') else None
    if config['training_speeds'] != expected or config['matched_to'] != matched:
        raise ValueError('Condition and speed/matching scope disagree')
    network, training = config['network'], config['training']
    if (network['activation'] != 'relu' or network['target_scale_rad_s'] <= 0
            or not network['hidden_sizes'] or any(type(v) is not int or v < 1 for v in network['hidden_sizes'])):
        raise ValueError('Invalid MLP network')
    if training['optimizer'] != 'adam' or training['selection'] != 'lowest_equal_speed_validation_mse':
        raise ValueError('Unsupported optimizer or selection rule')
    if any(type(training[k]) is not int or training[k] < 1
           for k in ('updates', 'batch_size', 'validation_interval', 'threads')):
        raise ValueError('Invalid update/batch/validation/thread budget')
    if training['learning_rate'] <= 0 or training['batch_size'] < len(expected):
        raise ValueError('Invalid learning rate or balanced batch size')
    seeds = training['seeds']
    if not seeds or any(type(s) is not int or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('Seeds must be unique nonnegative integers')


class SpeedMLP(nn.Module):
    def __init__(self, mean, scale, network):
        super().__init__()
        self.register_buffer('x_mean', torch.tensor(mean, dtype=torch.float32))
        self.register_buffer('x_scale', torch.tensor(scale, dtype=torch.float32))
        self.target_scale = network['target_scale_rad_s']
        layers = []
        widths = [6, *network['hidden_sizes'], 1]
        for i, (left, right) in enumerate(zip(widths[:-1], widths[1:])):
            layers.append(nn.Linear(left, right))
            if i < len(widths)-2:
                layers.append(nn.ReLU())
        self.layers = nn.Sequential(*layers)

    def forward(self, values):
        return self.layers((values-self.x_mean)/self.x_scale).squeeze(-1) * self.target_scale


def select_pools(train, config, seed):
    """One contiguous window block per speed for equal-total-sample controls."""
    rng = np.random.default_rng(seed)
    speeds = config['training_speeds']
    if config['matched_to'] is None:
        return {s: np.arange(len(train[s]['y']), dtype=np.int64) for s in speeds}
    target = len(train[config['matched_to']]['y'])
    if target < len(speeds):
        raise ValueError('Matching target too small')
    sizes = [target//len(speeds) + (i < target % len(speeds)) for i in range(len(speeds))]
    pools = {}
    for speed, size in zip(speeds, sizes):
        n = len(train[speed]['y'])
        if size > n:
            raise ValueError(f'Cannot match {target} samples: insufficient {speed} training windows')
        start = int(rng.integers(0, n-size+1))
        pools[speed] = np.arange(start, start+size, dtype=np.int64)
    return pools


def balanced_scaler(train, pools):
    means = np.stack([train[s]['x'][index].mean(axis=0) for s, index in pools.items()])
    mean = means.mean(axis=0)
    variance = np.stack([np.mean((train[s]['x'][index]-mean)**2, axis=0) for s, index in pools.items()]).mean(axis=0)
    scale = np.sqrt(np.maximum(variance, 0))
    return mean, np.where(scale > np.finfo(float).eps*np.maximum(1., np.abs(mean)), scale, 1.)


def fit_seed(train, validation, config, seed, device='cpu'):
    torch.set_num_threads(config['training']['threads'])
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    pools = select_pools(train, config, seed)
    mean, scale = balanced_scaler(train, pools)
    model = SpeedMLP(mean, scale, config['network']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
    rng = np.random.default_rng(seed)
    speeds = config['training_speeds']
    tensors = {s: (torch.tensor(train[s]['x'], dtype=torch.float32, device=device),
                   torch.tensor(train[s]['y'], dtype=torch.float32, device=device)) for s in speeds}
    valid = {s: (torch.tensor(validation[s]['x'], dtype=torch.float32, device=device),
                 torch.tensor(validation[s]['y'], dtype=torch.float32, device=device)) for s in speeds}
    best, best_step, state, history = float('inf'), None, None, []
    budget = config['training']
    for step in range(1, budget['updates']+1):
        model.train()
        batches = []
        for i, speed in enumerate(speeds):
            size = budget['batch_size']//len(speeds) + ((i-step) % len(speeds) < budget['batch_size'] % len(speeds))
            indices = torch.as_tensor(rng.choice(pools[speed], size=size, replace=True), device=device)
            x, y = tensors[speed]
            batches.append((x[indices], y[indices]))
        x, y = torch.cat([b[0] for b in batches]), torch.cat([b[1] for b in batches])
        optimizer.zero_grad(set_to_none=True)
        loss = torch.mean(((model(x)-y)/config['network']['target_scale_rad_s'])**2)
        if not torch.isfinite(loss):
            raise ValueError(f'Nonfinite training loss at step {step}')
        loss.backward()
        optimizer.step()
        if step % budget['validation_interval'] == 0 or step == budget['updates']:
            model.eval()
            with torch.no_grad():
                errors = {s: float(torch.mean((model(v[0])-v[1])**2).cpu()) for s, v in valid.items()}
                train_mse = np.mean([float(torch.mean((model(tensors[s][0][pools[s]])
                                        -tensors[s][1][pools[s]])**2).cpu()) for s in speeds])
            score = float(np.mean(list(errors.values())))
            if not np.isfinite(score) or not np.isfinite(train_mse):
                raise ValueError('Nonfinite training/validation diagnostics')
            history.append({'seed': seed, 'step': step, 'training_mse_rad_s_squared': float(train_mse),
                            'validation_mse_rad_s_squared': score,
                            **{f'validation_{s}_mse': errors.get(s) for s in SPEEDS}})
            if score < best:
                best, best_step = score, step
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    result = {'seed': seed, 'target_unit': 'rad/s', 'state_dict': state, 'selected_step': best_step,
              'validation_mse_rad_s_squared': best, 'completed_updates': budget['updates'],
              'pools': {s: idx.tolist() for s, idx in pools.items()},
              'scaler_fit_scope': 'selected_training_pool_equal_speed_weights',
              'x_mean': mean.tolist(), 'x_scale': scale.tolist(), 'network': config['network']}
    return result, history


def predict(saved, values, device='cpu'):
    if saved.get('target_unit') != 'rad/s':
        raise ValueError('Expected rad/s model metadata; degree models must not be relabeled')
    model = SpeedMLP(saved['x_mean'], saved['x_scale'], saved['network']).to(device)
    model.load_state_dict(saved['state_dict'])
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(values, dtype=torch.float32, device=device)).cpu().numpy().astype(float)


def save_history(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_subject(config_path, dataset_manifest, subject, device='cpu', seeds=None, updates=None, pilot=False, output=None):
    config_path, dataset_manifest = Path(config_path).resolve(), Path(dataset_manifest).resolve()
    original = read_json(config_path)
    config = read_json(config_path)
    if (seeds is not None or updates is not None) and not pilot:
        raise ValueError('Budget/seed CLI overrides require --pilot')
    if seeds is not None:
        config['training']['seeds'] = seeds
    if updates is not None:
        config['training']['updates'] = updates
    validate_training_config(config)
    data = verify_dataset(dataset_manifest)
    if subject not in data['subjects'] or subject in data['excluded_subjects']:
        raise ValueError('Subject missing from prepared dataset or excluded')
    if read_json(configured_path(config['dataset_config'])) != data['config']:
        raise ValueError('Training config and prepared data protocol differ')
    # Matching conditions already include all three speeds; single-speed fits load only their own pool.
    train = {s: load_features(dataset_manifest, data, subject, s, 'train') for s in config['training_speeds']}
    validation = {s: load_features(dataset_manifest, data, subject, s, 'validation') for s in config['training_speeds']}
    for seed in config['training']['seeds']:
        select_pools(train, config, seed)  # preflight before reserving output
    root = Path(output).resolve() if output else configured_path(config['output'])
    if pilot and output is None:
        root = ROOT / 'outputs/ULTra-MoCap/speed_decoding/experiments/cli_overrides' / (
            f'pilot_rad_s_{config["condition"]}_{config["training"]["updates"]}_updates_seeds_' + '-'.join(map(str, config['training']['seeds']))) / 'mlp'
    run = new_run(root, f'velocity_rad_s_{subject}')
    manifest = {'schema': 1, 'status': 'training', 'pilot': pilot, 'subject': subject,
                'condition': config['condition'], 'target_unit': 'rad/s',
                'started_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                'timezone': 'Asia/Shanghai', 'config': config, 'config_path': str(config_path),
                'source_config_sha256': sha256(config_path), 'effective_config_digest': digest(config),
                'original_config': original, 'dataset_manifest': str(dataset_manifest),
                'dataset_manifest_sha256': sha256(dataset_manifest), 'dataset_fingerprint': data['fingerprint'],
                'code_sha256': training_code_hashes(), 'command': [sys.executable, *sys.argv],
                'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                             'scipy': scipy.__version__, 'torch': torch.__version__},
                'device': device, 'scope': data['scope'][subject], 'speed_bins': data['speed_bins'][subject],
                'completed_seeds': [], 'test_evaluated': False}
    for command, key in ((['git', 'rev-parse', 'HEAD'], 'git_commit'), (['git', 'status', '--porcelain'], 'git_status')):
        proc = subprocess.run(command, cwd=ROOT, capture_output=True, encoding='utf-8', errors='replace')
        manifest[key] = proc.stdout.strip() if proc.returncode == 0 else None
    write_json(run/'config.json', config)
    write_json(run/'manifest.json', manifest)
    selected, rows = [], []
    try:
        for seed in config['training']['seeds']:
            saved, history = fit_seed(train, validation, config, seed, device)
            selected.append(saved)
            rows.extend(history)
            torch.save({'schema': 1, 'subject': subject, 'target_unit': 'rad/s', 'config': config, 'dataset_fingerprint': data['fingerprint'],
                        'code_sha256': manifest['code_sha256'], 'models': selected}, run/'model.pt')
            save_history(run/'selection_history.csv', rows)
            manifest['completed_seeds'].append(seed)
            write_json(run/'manifest.json', manifest)
            print(f'{subject}/{config["condition"]} seed={seed} selected={saved["selected_step"]} '
                  f'validation_RMSE={np.sqrt(saved["validation_mse_rad_s_squared"]):.4f} rad/s', flush=True)
        manifest['status'] = 'trained_pending_evaluation'
        manifest['model_sha256'] = sha256(run/'model.pt')
        manifest['history_sha256'] = sha256(run/'selection_history.csv')
        write_json(run/'manifest.json', manifest)
        (run/'REPORT.md').write_text(f'# {subject} / {config["condition"]}\n\n'
            f'已完成 {len(selected)} 个种子，每种子 {config["training"]["updates"]} 次更新。'
            '目标单位为 rad/s，仅使用训练和验证数据；测试评价等待完整批次训练结束后统一执行。\n'
            '\n模型与标准化：model.pt；模型选择记录：selection_history.csv；复现范围：config.json、manifest.json。\n', encoding='utf-8')
    except BaseException as exc:
        manifest.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        write_json(run/'manifest.json', manifest)
        raise
    print(f'Trained (test pending): {run}', flush=True)
    return run
