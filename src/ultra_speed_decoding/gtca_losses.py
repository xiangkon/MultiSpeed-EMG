"""Trial objectives for balancing mixed-speed GTCA-Net training."""

import numpy as np
import torch


NORMALIZED = ('L3', 'L4')
GTCA_LOSSES = (*NORMALIZED, 'normal_compensation', 'group_rmse', 'normal_calibration',
               'normal_concordance', 'robust_flanks')


@torch.no_grad()
def prepare_gtca_loss(spec, y, train, pools, speeds, q):
    """Build a signed-error objective using only the training pools and batch indices."""
    if list(speeds) != ['slow', 'normal', 'fast']:
        raise ValueError('Expected Slow, Normal, Fast in that order')
    name = spec['name']
    if name not in GTCA_LOSSES:
        raise ValueError(f'Unknown GTCA-Net loss {name}')
    metadata = dict(spec)
    sizes = [len(train[s]['y']) for s in speeds]
    group = torch.as_tensor(np.repeat(np.arange(3), sizes), device=y.device)
    group_ids = torch.arange(3, device=y.device)[:, None]
    targets = y / q
    if name in ('normal_compensation', 'robust_flanks'):
        rms = np.array([np.sqrt(np.mean(train[s]['y'][pools[s]]**2)) for s in speeds])
        metadata['training_target_rms_rad_s'] = dict(zip(speeds, rms.tolist()))
        scale = np.maximum(rms, spec['rms_floor_rad_s']) / q
    if name in NORMALIZED:
        rms = np.array([np.sqrt(np.mean(train[s]['y'][pools[s]].astype(float)**2)) for s in speeds])
        if not np.isfinite(rms).all() or np.any(rms <= 0):
            raise ValueError('Expected positive finite training RMS for each speed')
        metadata['training_target_rms_rad_s'] = dict(zip(speeds, rms.tolist()))
        divisor = y.new_tensor(rms / q)
        weights = np.ones(3)
    elif name == 'normal_compensation':
        weights = scale ** (-2 * spec['alpha'])
        weights[1] *= spec['normal_multiplier']
    else:
        weights = np.array(spec['weights'], dtype=float)
    if weights.shape != (3,) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError('Expected three positive finite group weights')
    weights = y.new_tensor(weights / weights.sum())
    metadata['normalized_trial_weights'] = dict(zip(speeds, weights.tolist()))
    if name == 'robust_flanks':
        delta_sq = y.new_tensor((scale * spec['delta_rms_fraction']) ** 2)
    if name == 'group_rmse':
        smoothing = spec['smoothing_rad_s'] / q
    if name in ('normal_calibration', 'normal_concordance'):
        floor = (spec['scale_floor_rad_s'] / q) ** 2

    def objective(error, indices):
        batch_groups = group[indices]
        membership = (batch_groups == group_ids).to(error.dtype)
        average = membership / membership.sum(dim=1, keepdim=True)
        squared = error.square()
        if name == 'robust_flanks':
            # Stable pseudo-Huber, with unit coefficient on small squared residuals.
            robust = 2 * squared / (torch.sqrt(1 + squared / delta_sq[batch_groups]) + 1)
            fraction = spec['robust_fraction'] * (batch_groups != 1).to(error.dtype)
            squared = squared + fraction * (robust - squared)
        mse = (average * squared).sum(dim=1)
        if name == 'L3':
            return (mse / divisor.square()).mean()
        if name == 'L4':
            return (mse.sqrt() / divisor).mean()
        if name == 'group_rmse':
            return (weights * (torch.sqrt(mse + smoothing**2) - smoothing)).sum()
        loss = (weights * mse).sum()
        if name in ('normal_compensation', 'robust_flanks'):
            return loss

        normal = average[1]
        actual = targets[indices]
        centered = actual - (normal * actual).sum()
        variance = (normal * centered.square()).sum()
        bias = (normal * error).sum()
        if name == 'normal_calibration':
            # Penalize error in the mean and its projection on centered targets.
            gain_error = (normal * centered * error).sum().square() / variance.clamp_min(floor)
            penalty = spec['bias_penalty'] * bias.square() + spec['gain_penalty'] * gain_error
        else:
            pred_centered = centered + error - bias
            pred_variance = (normal * pred_centered.square()).sum()
            # MSE / (var(pred) + var(actual) + bias²) equals 1 - concordance.
            gap = mse[1] / (variance + pred_variance + bias.square()).clamp_min(floor)
            penalty = spec['coefficient'] * variance * gap
        return loss + weights[1] * penalty

    return objective, metadata
