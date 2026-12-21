"""Losses that use the speed trial of each training window."""

import numpy as np
import torch


@torch.no_grad()
def prepare_trial_loss(spec, model, x, y, train, pools, speeds, q, reference):
    if speeds != ['slow', 'normal', 'fast']:
        raise ValueError('Trial losses require the complete three-speed mixed training pool')
    name = spec['name']
    groups = torch.as_tensor(np.repeat(np.arange(3), [len(train[s]['y']) for s in speeds]), device=y.device)
    group_ids = torch.arange(3, device=y.device)[:, None]
    metadata = dict(spec)
    weights = None
    limits = None
    robust_delta = None
    sample_weights = None
    slow_tail_threshold = None
    if name == 'slow_weighted_mse':
        weights = [spec['slow_weight'], 1., 1.]
    elif name in ('scale_normalized_mse', 'scale_normalized_pseudo_huber',
                  'scale_normalized_low_amplitude_mse', 'scale_normalized_slow_tail_mse'):
        rms = np.array([np.sqrt(np.mean(train[s]['y'][pools[s]]**2)) for s in speeds])
        effective_rms = np.maximum(rms, spec['rms_floor_rad_s'])
        weights = (q / effective_rms)**(2 * spec['alpha'])
        weights[0] *= spec.get('slow_multiplier', 1.)
        metadata['training_target_rms_rad_s'] = dict(zip(speeds, rms.tolist()))
        if name == 'scale_normalized_pseudo_huber':
            deltas = spec['delta_rms_fraction'] * effective_rms
            robust_delta = torch.as_tensor(deltas / q, device=y.device, dtype=y.dtype)
            metadata['trial_delta_rad_s'] = dict(zip(speeds, deltas.tolist()))
        elif name == 'scale_normalized_low_amplitude_mse':
            band = spec['amplitude_rms_fraction'] * effective_rms[0]
            sample_weights = 1 + spec['amplitude_bonus'] * torch.exp(-(y / band).square())
            sample_weights = torch.where(groups == 0, sample_weights, 1.)
            metadata['slow_amplitude_band_rad_s'] = float(band)
        elif name == 'scale_normalized_slow_tail_mse':
            threshold = spec['tail_rms_fraction'] * effective_rms[0]
            slow_tail_threshold = float(threshold / q)
            metadata['slow_tail_threshold_rad_s'] = float(threshold)
    elif name == 'guarded_slow_mse':
        initial = {key: val.detach().clone() for key,val in model.state_dict().items()}
        model.load_state_dict(reference)
        model.eval()
        offsets = np.cumsum([0]+[len(train[s]['y']) for s in speeds[:-1]])
        limits = []
        for speed,offset in zip(speeds[1:],offsets[1:]):
            indices = torch.as_tensor(pools[speed]+offset,device=y.device)
            errors = torch.cat([model(x[i])[:, 0]-y[i] for i in indices.split(256)])
            limits.append(errors.square().mean().item() * (1+spec['allowed_rmse_increase'])**2)
        model.load_state_dict(initial)
        model.train()
        metadata['normal_fast_training_mse_limits'] = dict(zip(speeds[1:],limits))
        limits = torch.as_tensor(limits,device=y.device,dtype=y.dtype) / q**2
    else:
        raise ValueError(f'Unknown trial loss: {name}')
    if weights is not None:
        weights = torch.as_tensor(weights,device=y.device,dtype=y.dtype)
        weights = weights / weights.sum()
        metadata['normalized_trial_weights'] = dict(zip(speeds,weights.tolist()))

    def objective(squared_errors, indices):
        membership = (groups[indices] == group_ids).to(squared_errors.dtype)
        if sample_weights is not None:
            membership = membership * sample_weights[indices]
        if robust_delta is not None:
            delta = robust_delta[groups[indices]]
            squared_errors = 2 * squared_errors / (torch.sqrt(1 + squared_errors / delta.square()) + 1)
        if slow_tail_threshold is not None:
            excess = (torch.sqrt(squared_errors.clamp_min(1e-12)) - slow_tail_threshold).clamp_min(0)
            squared_errors = squared_errors + spec['tail_bonus'] * membership[0] * excess.square()
        means = (membership*squared_errors).sum(dim=1) / membership.sum(dim=1)
        if limits is not None:
            excess = (means[1:]-limits).clamp_min(0)
            return means[0]+spec['penalty']*excess.square().sum()
        return (means*weights).sum()

    return objective, metadata
