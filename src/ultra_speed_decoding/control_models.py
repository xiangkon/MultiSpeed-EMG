"""Zero-penalty regression and a CNN without recurrence for the ULTra study."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.motion_decoding.models import fit_scaler, ridge_predict, trial_weights
from src.preprocessing.emg import sha256
from . import additional_models as shared
from .data import SPEEDS

MODELS = ('ols', 'cnn', 'cnn_expand', 'cnn_deep')


def code_hashes():
    return {**shared.code_hashes(), 'src/ultra_speed_decoding/control_models.py': sha256(Path(__file__))}


def validate_config(config):
    model, train, net = shared._validate_protocol(config, MODELS)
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


def load_model_features(dataset_path, data, subject, speed, split, config):
    return shared.load_model_features(dataset_path, data, subject, speed, split, config)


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


def _fit_ols(train, validation, config, seed, pools):
    speeds = config['training_speeds']
    x, y, groups = shared._linear_samples(train, pools, speeds)
    fitted = _weighted_ols(x, y, groups)
    errors = {s: np.mean((ridge_predict(fitted, validation[s]['x'])[:, 0]-validation[s]['y'])**2) for s in speeds}
    train_mse = float(np.average((ridge_predict(fitted, x)[:, 0]-y[:, 0])**2, weights=trial_weights(groups)))
    score = shared._finite_mean(errors.values())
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
    return shared._cnn(train, validation, pools, config, seed, device, factory=SpeedCNN)


def predict(saved, features):
    return shared.predict(saved, features, factory=SpeedCNN)


def train_subject(config_path, dataset_path, subject, device='cpu', seeds=None, updates=None, pilot=False, output=None):
    return shared._train_subject(config_path, dataset_path, subject, device, seeds, updates, pilot, output,
                                 validate=validate_config, sources=code_hashes, fit_linear=_fit_ols, factory=SpeedCNN)
