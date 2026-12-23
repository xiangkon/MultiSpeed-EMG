"""SATNet-inspired encoder for single-target right-elbow velocity regression."""

import math

import torch
from torch import nn


class Inception1d(nn.Module):
    """Fuse pointwise, short, long, and pooled features at each time step."""

    def __init__(self, kernels=(5, 9), branch_channels=12):
        super().__init__()
        short, long = kernels
        channels = branch_channels
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(16, channels, 1), nn.LeakyReLU(0.3)),
            self.temporal_branch(channels, short),
            self.temporal_branch(channels, long),
            nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1),
                          nn.Conv1d(16, channels, 1), nn.LeakyReLU(0.3)),
        ])

    @staticmethod
    def temporal_branch(channels, kernel):
        return nn.Sequential(nn.Conv1d(16, channels, 1), nn.LeakyReLU(0.3),
                             nn.Conv1d(channels, channels, kernel, padding=kernel//2), nn.LeakyReLU(0.3))

    def forward(self, x):
        return torch.cat([branch(x) for branch in self.branches], dim=1)


class SAT(nn.Module):
    """Shared sequence readout for the waveform and TD frontends."""

    tokens = 20

    def setup_readout(self):
        self.embedding = nn.Linear(48, 64)
        self.position = nn.Parameter(torch.empty(1, self.tokens, 64))
        nn.init.normal_(self.position, std=0.02)
        self.encoder = nn.Sequential(*[
            nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=256, dropout=0.2,
                                       activation='gelu', batch_first=True, norm_first=True)
            for _ in range(2)
        ])
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 32), nn.GELU(),
                                  nn.Dropout(0.2), nn.Linear(32, 1))

    def readout(self, sequence):
        encoded = self.encoder(self.embedding(sequence.transpose(1, 2)) + self.position)
        return self.head(encoded[:, -1]) * self.target_scale


class WaveformFrontend(nn.Module):
    """Common muscle convolution and temporal pooling for continuous EMG."""

    samples = 400

    def __init__(self, mean, scale, target_scale=math.radians(100)):
        super().__init__()
        mean, scale = (torch.as_tensor(values, dtype=torch.float32) for values in (mean, scale))
        if (mean.shape != (2,) or scale.shape != (2,)
                or not torch.isfinite(mean).all() or not torch.isfinite(scale).all()
                or not (scale > 0).all() or not math.isfinite(target_scale) or target_scale <= 0):
            raise ValueError('Expected finite two-channel statistics and positive scales')
        self.register_buffer('emg_mean', mean.reshape(1, 2, 1).clone())
        self.register_buffer('emg_scale', scale.reshape(1, 2, 1).clone())
        self.register_buffer('target_scale', torch.tensor(target_scale, dtype=torch.float32))

        self.muscle_stems = nn.ModuleList([
            nn.Sequential(nn.Conv1d(1, 8, 9, padding=4), nn.LeakyReLU(0.3), nn.MaxPool1d(4))
            for _ in range(2)
        ])
        self.token_pool = nn.AvgPool1d(5)

    def normalize_waveform(self, emg):
        if emg.ndim != 3 or emg.shape[1:] != (2, self.samples):
            raise ValueError(f'Expected EMG [batch, 2, {self.samples}]')
        return (emg - self.emg_mean) / self.emg_scale

    def waveform_features(self, emg):
        x = self.normalize_waveform(emg)
        return torch.cat([stem(x[:, i:i+1]) for i, stem in enumerate(self.muscle_stems)], dim=1)


class RawSAT(WaveformFrontend, SAT):
    """Map preprocessed EMG [batch, 2, 400] in µV to [batch, 1] in rad/s."""

    def __init__(self, mean, scale, target_scale=math.radians(100)):
        super().__init__(mean, scale, target_scale)
        self.inception = Inception1d()
        self.setup_readout()

    def forward(self, emg):
        x = self.waveform_features(emg)
        return self.readout(self.token_pool(self.inception(x)))


def build_raw_sat(mean, scale, target_scale, ablation=None):
    """Build the RawSAT reference or a temporal model used by GTCA-Net."""
    if ablation is None:
        return RawSAT(mean, scale, target_scale)
    from .temporal_components import CANDIDATES, ComponentTemporalModel
    if ablation not in CANDIDATES:
        raise ValueError(f'Unknown temporal model: {ablation}')
    return ComponentTemporalModel(mean, scale, target_scale, **CANDIDATES[ablation])
