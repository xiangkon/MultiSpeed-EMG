"""GTCA variants for conditional gain and cycle-amplitude supervision."""
import math

import torch
from torch import nn

from src.ultra_speed_decoding.gtca_net import GTCANet
from .losses import objective


class AdaptiveGTCA(GTCANet):
    """Inputs are standardized EMG only. Predictions are in units of q."""

    def __init__(self, kind, spec, q, amplitude_center):
        super().__init__(target_scale=1.)
        if kind not in ('gain', 'decoupled'):
            raise ValueError(kind)
        self.kind = kind
        self.gain_range = spec['gain_range']
        self.bias_range = spec['bias_range_rad_s']/q
        self.log_range = math.log(spec['amplitude_range_factor'])
        self.register_buffer('log_center',torch.tensor(math.log(amplitude_center/q),dtype=torch.float32))
        self.modulator = nn.Sequential(nn.Linear(64+8,24), nn.GELU(),
                                       nn.Linear(24,2 if kind=='gain' else 1))
        # Start at the uncorrected GTCA output or the pooled training amplitude.
        nn.init.zeros_(self.modulator[-1].weight)
        nn.init.zeros_(self.modulator[-1].bias)

    def components(self, x):
        local = self.token_pool(self.frontend(self.waveform_features(x)))
        h = self.readout(self.blocks(self.embedding(local.transpose(1,2))+self.position))
        base = self.head(h).flatten()
        # Preserve amplitude and its trend in four successive 50 ms bins per muscle.
        energy = x.reshape(-1,2,4,100).square().mean(-1)
        rms = torch.log1p(torch.sqrt(energy+1e-8)).flatten(1)
        control = self.modulator(torch.cat((self.head[0](h),rms),dim=1)).tanh()
        if self.kind=='gain':
            gain = 1+self.gain_range*control[:,0]
            bias = self.bias_range*control[:,1]
            return gain*base+bias, base, gain, bias
        log_amp = self.log_center+self.log_range*control[:,0]
        return base*log_amp.exp(), base, log_amp.exp(), log_amp

    def forward(self,x):
        return self.components(x)[0]


def loss(parts, truth, group_rms, amplitude, kind, spec):
    pred,base,scale,extra = parts
    if len(group_rms)==1:
        main = (pred-truth).square().mean()
    else:
        main = objective(spec['mixed_loss'],pred.reshape(2,-1),truth.reshape(2,-1),
                         group_rms,0.,1e-6)
    if kind=='gain':
        return main+spec['identity_weight']*((scale-1).square()+extra.square()).mean()
    shape = (base-truth/amplitude).square().mean()
    level = (extra-amplitude.log()).square().mean()
    return main+spec['waveform_weight']*shape+spec['log_amplitude_weight']*level
