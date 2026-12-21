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


class JointStemRawSAT(RawSAT):
    """Fuse both channels at the input convolution with the same temporal timing."""

    def __init__(self, mean, scale, target_scale):
        super().__init__(mean, scale, target_scale)
        with torch.random.fork_rng(devices=[]):
            self.muscle_stems = nn.Sequential(nn.Conv1d(2, 16, 9, padding=4), nn.LeakyReLU(0.3),
                                            nn.MaxPool1d(4))

    def waveform_features(self, emg):
        return self.muscle_stems(self.normalize_waveform(emg))


class RecurrentEncoder(nn.Module):
    """Use the same token input, output width, and final-token readout as RawSAT."""

    def __init__(self):
        super().__init__()
        self.first = nn.LSTM(64, 80, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.second = nn.LSTM(80, 80, batch_first=True)
        self.projection = nn.Linear(80, 64)

    def forward(self, sequence):
        encoded, _ = self.first(sequence)
        encoded, _ = self.second(self.dropout(encoded))
        return self.projection(encoded)


class CNNLSTMEncoder(nn.Module):
    """The recurrent block from CNN-LSTM with the RawSAT token interface."""

    def __init__(self, token_pool=1):
        super().__init__()
        self.token_pool = nn.AvgPool1d(token_pool) if token_pool > 1 else None
        self.lstm = nn.LSTM(64, 64, num_layers=3, batch_first=True, dropout=0., bidirectional=False)

    def forward(self, sequence):
        if self.token_pool is not None:
            sequence = self.token_pool(sequence.transpose(1, 2)).transpose(1, 2).contiguous()
        encoded, _ = self.lstm(sequence)
        return encoded


BRANCH_COMPARISON_VARIANTS = (
    'six_branches', 'cnn_lstm_encoder', 'cnn_lstm_encoder_5_tokens', 'single_scale_cnn_lstm_encoder_5_tokens',
)
NORMALIZED_COMPONENT_VARIANTS = ('joint_stem', 'single_scale', 'cnn_lstm_encoder')
TEMPORAL_VARIANTS = ('narrow_context', 'terminal_query', 'fixed_history')


class HistoryReadout(nn.Module):
    """Aggregate the window into one terminal token using four temporal weight profiles."""

    def __init__(self, layer, tokens, dynamic):
        super().__init__()
        self.norm = layer.norm1
        self.dropout = layer.dropout1
        self.ff = nn.Sequential(layer.norm2, layer.linear1, nn.GELU(), layer.dropout,
                                layer.linear2, layer.dropout2)
        if dynamic:
            self.attention = layer.self_attn
        else:
            self.attention = None
            self.weights = nn.Parameter(torch.zeros(4, tokens))
            self.value = nn.Linear(64, 64)
            with torch.no_grad():
                self.value.weight.copy_(layer.self_attn.in_proj_weight[128:])
                self.value.bias.copy_(layer.self_attn.in_proj_bias[128:])
            self.output = layer.self_attn.out_proj
            self.weight_dropout = nn.Dropout(layer.self_attn.dropout)

    def forward(self, sequence):
        values = self.norm(sequence)
        if self.attention is not None:
            context, _ = self.attention(values[:, -1:], values, values, need_weights=False)
        else:
            weights = self.weight_dropout(self.weights.softmax(-1).expand(sequence.size(0), -1, -1))
            projected = self.value(values).unflatten(-1, (4, 16)).transpose(1, 2)
            context = self.output((weights.unsqueeze(-1) * projected).sum(2).flatten(1))[:, None]
        terminal = sequence[:, -1:] + self.dropout(context)
        return terminal + self.ff(terminal)


class DualReadoutRawSAT(nn.Module):
    """Average independently fitted narrow-context and terminal-query predictions."""

    def __init__(self, mean, scale, target_scale):
        super().__init__()
        self.context = build_raw_sat(mean, scale, target_scale, 'narrow_context')
        self.terminal = build_raw_sat(mean, scale, target_scale, 'terminal_query')

    def forward(self, emg):
        return (self.context(emg) + self.terminal(emg)) * 0.5


class LaggedQueryReadout(nn.Module):
    """Retain four ordered subwindow means alongside a content-weighted terminal token."""

    def __init__(self, query):
        super().__init__()
        self.query = query
        self.lag_projection = nn.Linear(4 * 64, 64, bias=False)
        nn.init.zeros_(self.lag_projection.weight)

    def forward(self, sequence):
        bands = sequence.unflatten(1, (4, 5)).mean(2).flatten(1)
        return self.query(sequence) + self.lag_projection(bands)[:, None]


class CompressedSATPair(nn.Module):
    """Average two compressed SS-RawSAT branches from adjacent initialization seeds."""

    def __init__(self, mean, scale, target_scale):
        super().__init__()
        self.branches = nn.ModuleList(build_raw_sat(mean, scale, target_scale, 'compressed_context')
                                      for _ in range(2))

    def forward(self, emg):
        return (self.branches[0](emg) + self.branches[1](emg)) * 0.5


def build_raw_sat(mean, scale, target_scale, ablation=None):
    """Replace only the configured modules after initializing the common model."""
    if ablation is not None and ablation.startswith('c') and ablation[1:3].isdigit():
        from .temporal_components import CANDIDATES, ComponentTemporalModel
        return ComponentTemporalModel(mean, scale, target_scale, **CANDIDATES[ablation])
    if ablation == 'dual_readout':
        return DualReadoutRawSAT(mean, scale, target_scale)
    if ablation == 'compressed_pair':
        return CompressedSATPair(mean, scale, target_scale)
    if ablation == 'compressed_context':
        model = build_raw_sat(mean, scale, target_scale, 'single_scale')
        with torch.random.fork_rng(devices=[]):
            for layer in model.encoder:
                layer.linear1 = nn.Linear(64, 32)
                layer.linear2 = nn.Linear(32, 64)
            model.encoder[1] = HistoryReadout(model.encoder[1], model.tokens, True)
        return model
    if ablation == 'lagged_query':
        model = build_raw_sat(mean, scale, target_scale, 'terminal_query')
        with torch.random.fork_rng(devices=[]):
            model.encoder = LaggedQueryReadout(model.encoder)
        return model
    if ablation == 'joint_stem':
        return JointStemRawSAT(mean,scale,target_scale)
    if ablation in TEMPORAL_VARIANTS:
        model = build_raw_sat(mean, scale, target_scale, 'single_scale')
        with torch.random.fork_rng(devices=[]):
            for layer in model.encoder:
                layer.linear1 = nn.Linear(64, 64)
                layer.linear2 = nn.Linear(64, 64)
            if ablation != 'narrow_context':
                model.encoder = HistoryReadout(model.encoder[0], model.tokens, ablation == 'terminal_query')
        return model
    model = RawSAT(mean, scale, target_scale)
    if ablation is None:
        return model
    if ablation in BRANCH_COMPARISON_VARIANTS:
        with torch.random.fork_rng(devices=[]):
            if ablation == 'six_branches':
                model.inception.branches.extend(Inception1d.temporal_branch(12, k) for k in (13, 21))
                model.embedding = nn.Linear(72, model.embedding.out_features)
            else:
                token_pool = 4 if ablation.endswith('_5_tokens') else 1
                model.encoder = CNNLSTMEncoder(token_pool=token_pool)
        if ablation == 'single_scale_cnn_lstm_encoder_5_tokens':
            with torch.random.fork_rng(devices=[]):
                model.inception = nn.Sequential(nn.Conv1d(16, 48, 3, padding=1), nn.LeakyReLU(0.3))
        return model
    if ablation in CAPACITY_VARIANTS:
        inception_width, feedforward_width = CAPACITY_VARIANTS[ablation]
        if inception_width is not None:
            with torch.random.fork_rng(devices=[]):
                model.inception = Inception1d(branch_channels=inception_width)
                model.embedding = nn.Linear(4 * inception_width, model.embedding.out_features)
        if feedforward_width is not None:
            with torch.random.fork_rng(devices=[]):
                for layer in model.encoder:
                    width = layer.linear1.in_features
                    layer.linear1 = nn.Linear(width, feedforward_width)
                    layer.linear2 = nn.Linear(feedforward_width, width)
        return model
    if ablation not in ('single_scale', 'lstm', 'single_scale_lstm'):
        raise ValueError(f'Unknown RawSAT ablation: {ablation}')
    if ablation in ('single_scale', 'single_scale_lstm'):
        with torch.random.fork_rng(devices=[]):
            model.inception = nn.Sequential(nn.Conv1d(16, 48, 3, padding=1), nn.LeakyReLU(0.3))
    if ablation in ('lstm', 'single_scale_lstm'):
        with torch.random.fork_rng(devices=[]):
            model.encoder = RecurrentEncoder()
    return model


CAPACITY_VARIANTS = {
    'wide_inception': (32, None),
    'wide_feedforward': (None, 320),
    'wide_both': (32, 320),
}


class TDSAT(SAT):
    """Map RMS, MAV and WL [batch, 3, 2, 20] to [batch, 1] in rad/s."""

    def __init__(self, mean, scale, target_scale=math.radians(100)):
        super().__init__()
        mean, scale = (torch.as_tensor(values, dtype=torch.float32) for values in (mean, scale))
        if (mean.numel() != 6 or scale.numel() != 6
                or not torch.isfinite(mean).all() or not torch.isfinite(scale).all()
                or not (scale > 0).all() or not math.isfinite(target_scale) or target_scale <= 0):
            raise ValueError('Expected finite feature-by-muscle statistics and positive scales')
        self.register_buffer('td_mean', mean.reshape(1, 3, 2, 1).clone())
        self.register_buffer('td_scale', scale.reshape(1, 3, 2, 1).clone())
        self.register_buffer('target_scale', torch.tensor(target_scale, dtype=torch.float32))
        self.muscle_stems = nn.ModuleList([
            nn.Sequential(nn.Conv1d(3, 8, 3, padding=1), nn.LeakyReLU(0.3))
            for _ in range(2)
        ])
        self.inception = Inception1d(kernels=(3, 5))
        self.setup_readout()

    def forward(self, features):
        if features.ndim != 4 or features.shape[1:] != (3, 2, self.tokens):
            raise ValueError(f'Expected TD features [batch, 3, 2, {self.tokens}]')
        x = (features - self.td_mean) / self.td_scale
        x = torch.cat([stem(x[:, :, i, :]) for i, stem in enumerate(self.muscle_stems)], dim=1)
        return self.readout(self.inception(x))
