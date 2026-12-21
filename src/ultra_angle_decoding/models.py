"""Apply the established ULTra architectures and fitting routines to IK angles."""
from datetime import datetime
from pathlib import Path
import platform
import sys
from zoneinfo import ZoneInfo

from src.ultra_speed_decoding import additional_models, control_models, training
import numpy as np
import scipy
import torch

from src.motion_decoding.models import ridge_predict
from src.preprocessing.emg import sha256
from src.ultra_speed_decoding.data import ROOT, configured_path, load_features, write_json
from src.visualization.ultra import read_ik

EXPERIMENT = 'ultra_angle_hypotheses'
VALIDATORS = {
    'ols': control_models.validate_config,
    'ridge': additional_models.validate_config,
    'mlp': training.validate_training_config,
    'cnn_deep': control_models.validate_config,
    'cnn_lstm': additional_models.validate_config,
}
NEURAL = ('mlp', 'cnn_deep', 'cnn_lstm')
TEMPORAL = ('cnn_deep', 'cnn_lstm')


def code_hashes():
    files = ('models.py', 'cli.py', 'evaluation.py')
    paths = [f'src/ultra_angle_decoding/{name}' for name in files]
    paths += ['scripts/ultra_angle_decoder.py', 'src/ultra_speed_decoding/evaluation.py',
              'src/ultra_speed_decoding/cli.py']
    return {**control_models.code_hashes(), **{path: sha256(ROOT/path) for path in paths}}


def solver_config(config):
    # The existing fitters operate on the supplied numeric arrays. Their option
    # names are retained at this boundary to preserve historical speed hashes.
    options = dict(config['network'])
    if config['model'] in NEURAL:
        options['target_scale_rad_s'] = options.pop('target_scale_rad')
        if not np.isfinite(options['target_scale_rad_s']):
            raise ValueError('Expected a finite target scale')
    return {**config, 'experiment': 'ultra_speed_hypotheses', 'target_unit': 'rad/s',
            'network': options}


def validate_config(config):
    model = config['model']
    if (config['experiment'] != EXPERIMENT or config['target_unit'] != 'rad'
            or model not in VALIDATORS or config['device'] != ('cuda' if model in NEURAL else 'cpu')):
        raise ValueError(f'Invalid angle model protocol: {model}')
    VALIDATORS[model](solver_config(config))


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError('The angle neural models require CUDA in the pt environment.')


def load_split(dataset_path, data, subject, speed, split, config):
    if config['model'] in TEMPORAL:
        features = additional_models.load_model_features(
            dataset_path, data, subject, speed, split, {**config, 'model': 'cnn_lstm'})
    else:
        features = load_features(dataset_path, data, subject, speed, split)
    trial = data['scope'][subject][speed]
    base = Path(subject)/'Elbow Flexion'
    root = Path(data['data_root']).resolve()
    ik_paths = []
    for folder, extension in (('Processed IK', 'csv'), ('Raw IK', 'mot')):
        relative = base/folder/f"{trial['trial']}.{extension}"
        path = (root/relative).resolve()
        if not path.is_relative_to(root) or sha256(path) != data['source_hashes'][relative.as_posix()]:
            raise ValueError(f'Frozen IK source differs: {path}')
        ik_paths.append(path)
    time, angles, _ = read_ik(*ik_paths)
    positions = np.searchsorted(time, features['time']-1e-8)
    if (np.any(positions >= len(time))
            or not np.allclose(time[positions], features['time'], atol=1e-8, rtol=0)):
        raise ValueError(f'Angle targets do not match frozen windows: {subject}/{speed}/{split}')
    return {**features, 'y': angles[positions, 3], 'velocity': features['y']}


def fit_seed(train, validation, config, seed):
    name = config['model']
    options = solver_config(config)
    pools = training.select_pools(train, config, seed)
    if name == 'mlp':
        saved, rows = training.fit_seed(train, validation, options, seed, config['device'])
    elif name == 'cnn_deep':
        saved, rows = control_models._fit_cnn(train, validation, options, seed, pools, config['device'])
    elif name == 'cnn_lstm':
        saved, rows = additional_models._cnn(train, validation, pools, options, seed, config['device'])
    elif name == 'ols':
        saved, rows = control_models._fit_ols(train, validation, options, seed, pools)
    else:
        saved, rows = additional_models._ridge(train, validation, pools, options, seed)
    saved = {key.replace('_rad_s_squared', '_rad_squared'): value for key, value in saved.items()}
    history = [{key.replace('_rad_s_squared', '_rad_squared'): value for key, value in row.items()}
               for row in rows]
    return {**saved, 'model': name, 'seed': seed, 'target_unit': 'rad',
            'network': config['network'], 'pools': {s: ix.tolist() for s, ix in pools.items()}}, history


def predictor(saved):
    if saved['target_unit'] != 'rad':
        raise ValueError('Expected an angle checkpoint in radians')
    name = saved['model']
    if name not in NEURAL:
        weights = {key: np.asarray(value) for key, value in saved[name].items()}
        return lambda x: ridge_predict(weights, x)[:, 0]
    require_cuda()
    state = saved['state_dict']
    options = solver_config(saved)['network']
    factory = {'mlp': training.SpeedMLP, 'cnn_deep': control_models.SpeedCNN,
               'cnn_lstm': additional_models._network}[name]
    mean, scale = (state[key].cpu().numpy() for key in ('x_mean', 'x_scale'))
    model = factory(mean, scale, options).to('cuda')
    model.load_state_dict(state)
    model.eval()

    @torch.inference_mode()
    def predict(x):
        values = torch.as_tensor(x, dtype=torch.float32, device='cuda')
        return torch.cat([model(chunk).reshape(-1) for chunk in values.split(256)]).cpu().numpy().astype(float)

    return predict


def train_group(config, dataset_path, data, subject, provenance):
    validate_config(config)
    if config['model'] in NEURAL:
        require_cuda()
    torch.set_num_threads(1)
    train, validation = ({speed: load_split(dataset_path, data, subject, speed, split, config)
                          for speed in config['training_speeds']} for split in ('train', 'validation'))
    for seed in config['training']['seeds']:
        training.select_pools(train, config, seed)
    run = training.new_run(configured_path(config['output']), f'angle_rad_{subject}')
    manifest = {
        **provenance, 'status': 'training', 'subject': subject, 'config': config,
        'target_unit': 'rad', 'dataset_manifest': str(dataset_path),
        'dataset_fingerprint': data['fingerprint'], 'scope': data['scope'][subject],
        'speed_bins': data['speed_bins'][subject], 'command': [sys.executable, *sys.argv],
        'started_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), 'timezone': 'Asia/Shanghai',
        'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                     'scipy': scipy.__version__, 'torch': str(torch.__version__), 'cuda': torch.version.cuda},
        'device': config['device'], 'test_evaluated': False,
    }
    write_json(run/'config.json', config)
    write_json(run/'manifest.json', manifest)
    saved, history = [], []
    try:
        for seed in config['training']['seeds']:
            result, rows = fit_seed(train, validation, config, seed)
            saved.append(result)
            history.extend(rows)
            print(f"{subject}/{config['condition']}/{config['model']} seed={seed} "
                  f"validation RMSE={np.sqrt(result['validation_mse_rad_squared']):.4f} rad", flush=True)
        torch.save({'target_unit': 'rad', 'config': config, 'subject': subject,
                    'dataset_fingerprint': data['fingerprint'], 'models': saved}, run/'model.pt')
        training.save_history(run/'selection_history.csv', history)
        (run/'REPORT.md').write_text(
            f"# {subject} / {config['condition']} / {config['model']}\n\n"
            f"已完成 {len(saved)} 个种子的角度解码训练与验证（rad）。测试评价待执行。\n", encoding='utf-8')
        manifest.update(status='trained', model_sha256=sha256(run/'model.pt'),
                        history_sha256=sha256(run/'selection_history.csv'))
    except BaseException:
        manifest['status'] = 'failed'
        raise
    finally:
        write_json(run/'manifest.json', manifest)
    return run
