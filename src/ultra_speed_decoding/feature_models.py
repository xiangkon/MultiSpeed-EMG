"""Paired TD feature-group decoders for the 200 ms feature screen."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .additional_models import _network
from .moe import state_hash


class SummaryTD(nn.Module):
    """The original TD sequence encoder with one late-fusion summary."""
    def __init__(self, td, size, generator):
        super().__init__()
        original = td.hidden
        hidden = nn.Linear(original.in_features+size,original.out_features)
        with torch.no_grad():
            hidden.weight[:,:original.in_features].copy_(original.weight)
            hidden.weight[:,original.in_features:].uniform_(
                -1/math.sqrt(hidden.in_features),1/math.sqrt(hidden.in_features),generator=generator)
            hidden.bias.copy_(original.bias)
        td.hidden = hidden
        self.td = td
        self.summary_size = size

    def forward(self, features, summary):
        td = self.td
        shape = (td.feature_count,td.channels,td.sequence_length)
        if tuple(features.shape[1:]) != shape or summary.shape != (len(features),self.summary_size):
            raise ValueError('Expected original TD sequence and one standardized summary per window')
        x = ((features-td.x_mean.view(1,*shape[:2],1))/td.x_scale.view(1,*shape[:2],1))
        left = (td.kernel_time-1)//2
        pad = (left,td.kernel_time-1-left,0,0)
        x = td.pool(F.relu(td.conv1(F.pad(x,pad))))
        x = td.pool(F.relu(td.conv2(F.pad(x,pad))))
        sequence,_ = td.lstm(x.permute(0,3,1,2).contiguous().flatten(2))
        fused = torch.cat((td.dropout(sequence[:,-1]),summary),dim=1)
        return td.output(F.relu(td.hidden(fused)))*td.y_scale+td.y_mean


def select_inputs(arrays, stats, name):
    def clean(values, stat):
        const = np.asarray(stat['constant'],dtype=bool).reshape(values.shape[1:3])
        return np.where(const[None,:,:,None],np.asarray(stat['mean']).reshape(1,*const.shape,1),values)

    td = arrays['x']
    base = stats['td']
    summary_name = {'F3':'spectrum','F3C':'td_summary'}.get(name)
    extra = {'F2':'wave','F4':'relation','F5':'trend'}.get(name)
    data = {**{k:arrays[k] for k in ('y','time','tick','speed_bin','cycle_in_split','frozen_index','trial_id')},'x':td}
    scaler = {key:list(base[key]) for key in ('mean','scale')}
    if name == 'F1':
        wave = clean(arrays['wave'],stats['wave'])
        data['x'] = np.concatenate((td[:,:1],wave[:,[0,2]]),axis=1)
        for key in scaler:
            vals = stats['wave'][key]
            scaler[key] = scaler[key][:2]+vals[:2]+vals[4:6]
    elif extra:
        arr = arrays['relations' if extra=='relation' else 'trends' if extra=='trend' else 'wave']
        data['x'] = np.concatenate((td,clean(arr,stats[extra])),axis=1)
        for key in scaler:
            scaler[key] += stats[extra][key]
    elif summary_name:
        param = stats[summary_name]
        data['summary'] = np.where(param['constant'],0.,
                                   (arrays[summary_name]-np.asarray(param['mean']))/np.asarray(param['scale']))
    return data,scaler


def build_model(base, spec, name, scaler, seed):
    network = base['network']
    if name == 'F1':
        initial_mean,initial_scale = scaler['mean'],scaler['scale']
    else:
        initial_mean,initial_scale = scaler['mean'][:6],scaler['scale'][:6]
    td = _network(initial_mean,initial_scale,network)
    state = td.state_dict()
    shared = {k:v for k,v in state.items() if k not in ('x_mean','x_scale')}
    info = {'base_trainable_sha256':state_hash(shared)}
    cpu_state = torch.random.get_rng_state()
    generator = torch.Generator().manual_seed((seed+1)*71237)
    seq, summary = (spec['models'][name][k] for k in ('sequence_features','summary_features'))
    try:
        model = td
        if seq > 6:
            old = td.conv1
            increased = nn.Conv2d(seq//2,old.out_channels,old.kernel_size,stride=old.stride,
                                  padding=old.padding,dilation=old.dilation,groups=old.groups)
            with torch.no_grad():
                increased.weight[:,:3].copy_(old.weight)
                fan = increased.in_channels*math.prod(increased.kernel_size)
                increased.weight[:,3:].uniform_(-1/math.sqrt(fan),1/math.sqrt(fan),generator=generator)
                increased.bias.copy_(old.bias)
            td.conv1 = increased
            td.feature_count = seq//2
            td.x_mean = torch.tensor(scaler['mean'],dtype=torch.float32)
            td.x_scale = torch.tensor(scaler['scale'],dtype=torch.float32)
        elif summary:
            model = SummaryTD(td,summary,generator)
    finally:
        torch.random.set_rng_state(cpu_state)
    info.update(initialization_sha256=state_hash(model.state_dict()),
                parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad))
    return model,info
