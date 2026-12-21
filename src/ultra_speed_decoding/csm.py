"""Continuous speed targets and residual FiLM on the frozen TD architecture."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .additional_models import _network
from .data import SPEEDS
from .moe import state_hash


def calibration(train, factor, target_scale):
    targets = [train[s]['y'] for s in SPEEDS]
    per_trial = np.array([np.sqrt(np.mean(y**2)) for y in targets])
    pooled = np.concatenate(targets)
    magnitude = np.abs(pooled)
    sigma = float(np.sqrt(np.mean(pooled**2)))
    result = dict(trial_rms=dict(zip(SPEEDS, per_trial.tolist())),
                  trial_mean=float(per_trial.mean()), trial_std=float(per_trial.std(ddof=0)),
                  instant_mean=float(magnitude.mean()), instant_std=float(magnitude.std(ddof=0)),
                  sigma_train=sigma, lambda_physical=factor*sigma**2,
                  lambda_optimizer=factor*sigma**2 / target_scale**2)
    if (not np.isfinite([*per_trial, sigma, result['trial_mean'], result['instant_mean'],
                         result['trial_std'], result['instant_std']]).all()
            or min(result['trial_std'], result['instant_std']) <= 1e-8):
        raise ValueError('Invalid frozen training speed calibration')
    return result


def speed_targets(mode, trials, stats):
    if mode == 'trial_rms':
        return {s: np.full(len(trials[s]['y']), (stats['trial_rms'][s]-stats['trial_mean'])/stats['trial_std'])
                for s in SPEEDS}
    if mode == 'instant_magnitude':
        return {s: (np.abs(trials[s]['y'])-stats['instant_mean'])/stats['instant_std'] for s in SPEEDS}
    raise ValueError(f'Unknown speed target: {mode}')


class SpeedMapping(nn.Module):
    """Reuse the TD projection and output layer, with optional continuous FiLM."""
    def __init__(self, td, spec, film):
        super().__init__()
        self.projection, self.output = td.hidden, td.output
        self.register_buffer('target_mean', td.y_mean.clone())
        self.register_buffer('target_scale', td.y_scale.clone())
        td.hidden = nn.Identity()
        td.output = nn.Identity()
        self.encoder = td
        width, hidden = self.projection.in_features, self.projection.out_features
        self.speed_encoder = nn.Sequential(nn.Linear(width, spec['speed_hidden']), nn.ReLU(),
                                           nn.Linear(spec['speed_hidden'], 1))
        self.modulator = None
        if film:
            self.modulator = nn.Sequential(nn.Linear(1, spec['film_hidden']), nn.ReLU(),
                                           nn.Linear(spec['film_hidden'], 2*hidden))
            nn.init.zeros_(self.modulator[-1].weight)
            nn.init.zeros_(self.modulator[-1].bias)
        self.gamma_amplitude = spec['gamma_amplitude']
        self.beta_amplitude = spec['beta_amplitude']

    def encode(self, features):
        # Mirror the original TD forward up to the Dropout before its head.
        encoder = self.encoder
        shape = (encoder.feature_count, encoder.channels, encoder.sequence_length)
        if features.ndim != 4 or tuple(features.shape[1:]) != shape:
            raise ValueError('Expected [batch, features, channels, sequence_length]')
        x = ((features-encoder.x_mean.view(1, *shape[:2], 1))
             / encoder.x_scale.view(1, *shape[:2], 1))
        left = (encoder.kernel_time-1)//2
        padding = (left, encoder.kernel_time-1-left, 0, 0)
        x = encoder.pool(F.relu(encoder.conv1(F.pad(x, padding))))
        x = encoder.pool(F.relu(encoder.conv2(F.pad(x, padding))))
        sequence, _ = encoder.lstm(x.permute(0, 3, 1, 2).contiguous().flatten(2))
        return encoder.dropout(sequence[:, -1])

    def forward(self, features, mode='dynamic', fixed_z=None):
        if mode not in ('dynamic', 'identity', 'fixed', 'gamma_only', 'beta_only'):
            raise ValueError(f'Unknown inference mode: {mode}')
        if mode == 'fixed' and fixed_z is None:
            raise ValueError('Fixed modulation requires a training-window mean prediction')
        hidden = self.encode(features)
        u = F.relu(self.projection(hidden))
        z = self.speed_encoder(hidden)
        gamma, beta = torch.ones_like(u), torch.zeros_like(u)
        if self.modulator is not None and mode != 'identity':
            condition = torch.full_like(z, float(fixed_z)) if mode == 'fixed' else z
            rg, rb = self.modulator(condition).chunk(2, dim=1)
            if mode != 'beta_only':
                gamma = 1 + self.gamma_amplitude * torch.tanh(rg)
            if mode != 'gamma_only':
                beta = self.beta_amplitude * torch.tanh(rb)
        u_mod = gamma*u + beta
        omega = self.output(u_mod)*self.target_scale + self.target_mean
        return dict(omega=omega, z=z, u=u, gamma=gamma, beta=beta, u_mod=u_mod)


def make_csm(mean, scale, network, spec, model_id):
    td = _network(mean, scale, network)
    state = td.state_dict()
    hashes = dict(td_initialization_sha256=state_hash(state),
                  shared_backbone_sha256=state_hash({k: v for k,v in state.items()
                                                      if k.startswith(('conv1.', 'conv2.', 'lstm.'))}),
                  td_head_sha256=None if model_id == 'C1' else state_hash(
                      {k: v for k,v in state.items() if k.startswith(('hidden.', 'output.'))}),
                  speed_encoder_sha256=None)
    rng = torch.random.get_rng_state()
    try:
        model = td
        if model_id == 'C1':
            td.hidden = nn.Linear(td.hidden.in_features, spec['wide_hidden'])
            td.output = nn.Linear(spec['wide_hidden'], 1)
        elif spec['models'][model_id]['speed_target'] is not None:
            model = SpeedMapping(td, spec, spec['models'][model_id]['film'])
            hashes['speed_encoder_sha256'] = state_hash(model.speed_encoder.state_dict())
    finally:
        # Head construction must not shift the training Dropout stream.
        torch.random.set_rng_state(rng)
    hashes['initialization_sha256'] = state_hash(model.state_dict())
    return model, hashes


def angular_prediction(output):
    return (output['omega'] if isinstance(output, dict) else output)[:, 0]


def objective(output, actual, target_scale, speed_target=None, coefficient=0.):
    estimate = angular_prediction(output)
    if estimate.shape != actual.shape:
        raise ValueError('Mismatched angular velocity shapes')
    primary = ((estimate-actual)/target_scale).square().mean()
    auxiliary = primary.new_zeros(())
    if speed_target is not None:
        speed = output['z'][:, 0]
        if speed.shape != speed_target.shape:
            raise ValueError('Mismatched speed target shapes')
        auxiliary = (speed-speed_target).square().mean()
    return primary + coefficient*auxiliary, primary, auxiliary
