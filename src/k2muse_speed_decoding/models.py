"""Five-muscle K2MUSE decoders for standardized inputs and velocity divided by q."""

import torch
from torch import nn

from src.motion_decoding.models import FeatureCNNLSTM
from src.ultra_speed_decoding.temporal_components import TemporalBlock, TemporalReadout


MUSCLES = 5
STEM_WIDTH = 8
STEM_FEATURES = MUSCLES * STEM_WIDTH


class _Waveform(nn.Module):
    """CH5–CH9 have independent kernels. One grouped operation evaluates all five."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(MUSCLES, STEM_FEATURES, 9, padding=4, groups=MUSCLES),
            nn.LeakyReLU(0.3), nn.MaxPool1d(4),
        )
        self.token_pool = nn.AvgPool1d(5)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (MUSCLES, 400):
            raise ValueError('Expected standardized waveform [batch, 5, 400]')
        return self.decode(self.stem(x)).squeeze(-1)


class _GTCA(_Waveform):
    def __init__(self):
        super().__init__()
        self.frontend = nn.Sequential(nn.Conv1d(STEM_FEATURES, 64, 3, padding=1), nn.LeakyReLU(0.3))
        self.embedding = nn.Linear(64, 64)
        self.position = nn.Parameter(torch.empty(1, 20, 64))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.Sequential(*[
            TemporalBlock('convolution', 'gated', normalize=True, residual=True, dilation=d)
            for d in (1, 2)
        ])
        self.readout = TemporalReadout('terminal')
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 48), nn.GELU(),
                                  nn.Dropout(0.2), nn.Linear(48, 1))

    def decode(self, features):
        local = self.token_pool(self.frontend(features))
        sequence = self.embedding(local.transpose(1, 2)) + self.position
        return self.head(self.readout(self.blocks(sequence)))


class _Control(_Waveform):
    def decode(self, features):
        # [batch, 8 filters, 5 muscles, 20 time steps] for both waveform controls.
        pooled = self.token_pool(features).unflatten(1, (MUSCLES, STEM_WIDTH))
        return self.decoder(pooled.transpose(1, 2).contiguous())


class _CNNLSTM(_Control):
    def __init__(self):
        super().__init__()
        # The common decoder's affine transformations are identities in normalized units.
        self.decoder = FeatureCNNLSTM(
            [0.] * STEM_FEATURES, [1.] * STEM_FEATURES, [0.], [1.],
            channels=MUSCLES, feature_count=STEM_WIDTH, sequence_length=20,
            conv_filters=32, kernel_time=12, lstm_layers=3, lstm_hidden=80,
            fc_hidden=48, dropout=0.2,
        )


class _CNN(_Control):
    def __init__(self):
        super().__init__()
        # Same asymmetric padding and two pooling sites as the ULTra cnn_expand baseline.
        def conv(width_in, width_out):
            return (nn.ZeroPad2d((5, 6, 0, 0)), nn.Conv2d(width_in, width_out, (1, 12)), nn.ReLU())

        self.decoder = nn.Sequential(
            *conv(STEM_WIDTH, 32), nn.MaxPool2d((1, 2)),
            *conv(32, 64), *conv(64, 32), nn.MaxPool2d((1, 2)),
            nn.Flatten(), nn.Linear(32 * MUSCLES * 5, 48), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(48, 1),
        )


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(15, 96), nn.ReLU(), nn.Linear(96, 48),
                                    nn.ReLU(), nn.Linear(48, 1))

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != 15:
            raise ValueError('Expected standardized RMS/MAV/WL [batch, 15]')
        return self.layers(x).squeeze(-1)


_MODELS = {
    'gtca': (_GTCA, '五路独立卷积，每路8核，40→64融合卷积，两个64维门控时序块，窗末查询全窗注意力，48维回归头'),
    'cnn_lstm': (_CNNLSTM, '五路独立卷积，每路8核，两层32核时间卷积，三层80维单向LSTM，48维回归头'),
    'cnn': (_CNN, '五路独立卷积，每路8核，32→64→32核时间卷积，展平800维，48维回归头'),
    'mlp': (_MLP, '五路整窗RMS、MAV、WL共15维，96和48维ReLU隐藏层，线性输出'),
}


def build_model(name):
    """Return a fresh model mapping [B,5,400] (MLP [B,15]) to signed velocity/q [B]."""
    if name not in _MODELS:
        raise ValueError(f'Unknown K2MUSE model: {name}')
    return _MODELS[name][0]()


def descriptions():
    return {name: text for name, (_, text) in _MODELS.items()}
