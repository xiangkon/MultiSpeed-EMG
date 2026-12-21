"""Directly trained temporal models combining individual sequence-model components."""

import math

import torch
from torch import nn

from .raw_sat import WaveformFrontend


CANDIDATES = {
    'c01_channel': dict(mixing='none'),
    'c02_fixed': dict(mixing='fixed'),
    'c03_fixed_no_position': dict(mixing='fixed', position=False),
    'c04_fixed_no_norm': dict(mixing='fixed', normalize=False),
    'c05_fixed_no_residual': dict(mixing='fixed', residual=False),
    'c06_convolution': dict(mixing='convolution'),
    'c07_gated_convolution': dict(mixing='convolution', channel='gated'),
    'c08_terminal_attention': dict(mixing='convolution', channel='gated', readout='terminal'),
    'c09_summary_attention': dict(mixing='convolution', channel='gated', readout='summary'),
    'c10_attention_no_channel': dict(mixing='convolution', channel='none', readout='terminal'),
}


class ChannelTransform(nn.Module):
    """Apply an ordinary or multiplicatively gated nonlinear map at each time position."""

    def __init__(self, gated):
        super().__init__()
        self.gated = gated
        self.input = nn.Linear(64, 256 if gated else 128)
        self.output = nn.Linear(128, 64)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, sequence):
        hidden = self.input(sequence)
        if self.gated:
            values, gates = hidden.chunk(2, dim=-1)
            hidden = values * self.activation(gates)
        else:
            hidden = self.activation(hidden)
        return self.dropout(self.output(self.dropout(hidden)))


class TemporalBlock(nn.Module):
    """Compose temporal mixing and channel mapping, with optional norms and residuals."""

    def __init__(self, mixing, channel, normalize, residual, dilation):
        super().__init__()
        self.residual = residual
        self.mixing = None
        if mixing == 'fixed':
            self.mixing = nn.Linear(20, 20)
        elif mixing == 'convolution':
            self.mixing = nn.Conv1d(64, 64, 5, padding=2*dilation, dilation=dilation, groups=64)
        self.time_norm = nn.LayerNorm(64) if normalize and self.mixing is not None else nn.Identity()
        self.channel = None if channel == 'none' else ChannelTransform(channel == 'gated')
        self.channel_norm = nn.LayerNorm(64) if normalize and self.channel is not None else nn.Identity()
        self.dropout = nn.Dropout(0.2)

    def forward(self, sequence):
        if self.mixing is not None:
            mixed = self.mixing(self.time_norm(sequence).transpose(1, 2)).transpose(1, 2)
            mixed = self.dropout(mixed)
            sequence = sequence + mixed if self.residual else mixed
        if self.channel is not None:
            mapped = self.channel(self.channel_norm(sequence))
            sequence = sequence + mapped if self.residual else mapped
        return sequence


class TemporalReadout(nn.Module):
    """Read all time positions using fixed weights or a single additive scoring function."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.time_bias = nn.Parameter(torch.zeros(20))
        if kind != 'fixed':
            self.key = nn.Linear(64, 16)
            self.score = nn.Linear(16, 1, bias=False)
            if kind == 'terminal':
                self.query = nn.Linear(64, 16, bias=False)
            else:
                self.query = nn.Parameter(torch.zeros(16))

    def forward(self, sequence):
        if self.kind == 'fixed':
            weights = self.time_bias.softmax(0)[None, :, None]
        else:
            query = self.query(sequence[:, -1:]) if self.kind == 'terminal' else self.query
            logits = self.score(torch.tanh(self.key(sequence) + query)).squeeze(-1)
            weights = (logits + self.time_bias).softmax(-1).unsqueeze(-1)
        return (sequence * weights).sum(1)


class ComponentTemporalModel(WaveformFrontend):
    """Use the SS-RawSAT convolution frontend with a custom temporal encoder and readout."""

    def __init__(self, mean, scale, target_scale=math.radians(100), *, mixing='fixed',
                 channel='mlp', position=True, normalize=True, residual=True, readout='fixed'):
        super().__init__(mean, scale, target_scale)
        self.frontend = nn.Sequential(nn.Conv1d(16, 48, 3, padding=1), nn.LeakyReLU(0.3))
        self.embedding = nn.Linear(48, 64)
        if position:
            self.position = nn.Parameter(torch.empty(1, 20, 64))
            nn.init.normal_(self.position, std=0.02)
        else:
            self.register_buffer('position', torch.zeros(1, 20, 64))
        self.blocks = nn.Sequential(*[
            TemporalBlock(mixing, channel, normalize, residual, dilation) for dilation in (1, 2)
        ])
        self.readout = TemporalReadout(readout)
        self.head = nn.Sequential(nn.LayerNorm(64) if normalize else nn.Identity(),
                                  nn.Linear(64, 32), nn.GELU(), nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, emg):
        local = self.token_pool(self.frontend(self.waveform_features(emg)))
        sequence = self.embedding(local.transpose(1, 2)) + self.position
        return self.head(self.readout(self.blocks(sequence))) * self.target_scale
