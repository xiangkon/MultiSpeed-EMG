"""Dense three-expert regression head for the original TD encoder."""
import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .additional_models import _network


def state_hash(state):
    result = hashlib.sha256()
    for tensor in state.values():
        result.update(tensor.detach().cpu().numpy().tobytes())
    return result.hexdigest()


class DenseMoE(nn.Module):
    def __init__(self, td, expert_width, gate_width, experts):
        super().__init__()
        size = td.hidden.in_features
        self.register_buffer('target_scale', td.y_scale.clone())
        self.register_buffer('target_mean', td.y_mean.clone())
        td.hidden = nn.Identity()
        td.output = nn.Identity()
        td.y_scale.fill_(1)
        td.y_mean.zero_()
        self.encoder = td
        self.gate = nn.Sequential(nn.Linear(size, gate_width), nn.ReLU(), nn.Linear(gate_width, experts))
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(size, expert_width), nn.ReLU(), nn.Linear(expert_width, 1))
            for _ in range(experts)
        )

    def forward(self, features):
        hidden = self.encoder(features)
        logits = self.gate(hidden)
        gates = logits.softmax(dim=-1)
        experts = torch.cat([expert(hidden) for expert in self.experts], dim=-1)
        prediction = (gates * experts).sum(dim=-1) * self.target_scale + self.target_mean
        return prediction, logits, gates, experts * self.target_scale + self.target_mean


def make_model(mean, scale, network, spec, model_id):
    td = _network(mean, scale, network)
    original_hash = state_hash(td.state_dict())
    trunk_hash = state_hash({k: t for k, t in td.state_dict().items()
                             if k.startswith(('conv1.', 'conv2.', 'lstm.'))})
    if model_id == 'M1':
        td.hidden = nn.Linear(td.hidden.in_features, spec['wide_hidden'])
        td.output = nn.Linear(spec['wide_hidden'], 1)
    elif model_id in ('M2', 'M3', 'M4'):
        td = DenseMoE(td, network['fc_hidden'], spec['gate_hidden'], spec['experts'])
    return td, original_hash, trunk_hash


def instantaneous_class(speed, edges):
    magnitude = np.abs(speed)
    return (magnitude > edges['low_upper_rad_s']).astype(np.int64) + (
        magnitude > edges['medium_upper_rad_s']).astype(np.int64)


def isal_b_weights(actual_rad_s, near_stationary, low_upper, alpha):
    """L4 sample weights computed from the true physical velocity."""
    if not np.isfinite([near_stationary, low_upper, alpha]).all() or not (0 < near_stationary < low_upper and alpha >= 0):
        raise ValueError('Invalid ISAL-B edges or strength')
    amplitude = np.abs(actual_rad_s)
    return 1 + alpha * -np.expm1(-(amplitude / near_stationary)**2) / (1 + (amplitude / low_upper)**2)


def losses(output, actual, labels, scale, coefficient, regression_weights=None):
    if isinstance(output, tuple):
        prediction, logits, _, _ = output
    else:
        prediction, logits = output[:, 0], None
    if prediction.shape != actual.shape:
        raise ValueError('Prediction and target must be one-dimensional and aligned')
    squared = ((prediction - actual) / scale).square()
    if regression_weights is None:
        regression = squared.mean()
    else:
        if regression_weights.shape != actual.shape or regression_weights.requires_grad:
            raise ValueError('Invalid per-window regression weights')
        regression = (squared * regression_weights).sum() / regression_weights.sum()
    gate = F.cross_entropy(logits, labels) if labels is not None else regression.new_zeros(())
    return regression + coefficient * gate, regression, gate


def expert_regression(experts, actual, labels, scale):
    """Average the assigned expert MSE over classes present in this batch."""
    if (actual.ndim != 1 or labels.shape != actual.shape or labels.dtype != torch.long
            or experts.shape != (actual.numel(), 3) or not actual.numel()):
        raise ValueError('Expected one target and class per row of three expert predictions')
    membership = F.one_hot(labels, num_classes=3)
    assigned = experts.gather(1, labels[:, None]).squeeze(1)
    errors = ((assigned - actual) / scale).square()
    counts = membership.sum(dim=0)
    sums = (membership * errors[:, None]).sum(dim=0)
    loss = (sums / counts.clamp_min(1)).sum() / (counts > 0).sum()
    return loss, counts, sums
