"""Waveform adapters for the historical temporal CNNs and CNN-LSTM."""

from torch import nn

from src.motion_decoding.models import FeatureCNNLSTM
from .control_models import SpeedCNN
from .raw_sat import WaveformFrontend


WAVEFORM_MODELS = ('cnn', 'cnn_deep', 'cnn_expand', 'cnn_lstm')


class WaveformControl(WaveformFrontend):
    """CNN readouts for the RawSAT waveform timing, with direct token pooling."""

    def __init__(self, mean, scale, network, model):
        super().__init__(mean, scale, network['target_scale_rad_s'])
        stem_features = self.muscle_stems[0][0].out_channels
        self.model = model
        if model in ('cnn', 'cnn_deep', 'cnn_expand'):
            steps = network['sequence_length']
            if model == 'cnn_deep':
                blocks, filters, steps = SpeedCNN._deep_frontend(network, steps)
                first_conv = 0
            else:
                blocks, filters, steps = SpeedCNN._original_frontend(network, steps)
                first_conv = 1
            first = blocks[first_conv]
            blocks[first_conv] = nn.Conv2d(stem_features, first.out_channels, first.kernel_size,
                                          padding=first.padding)
            self.convolutions = nn.Sequential(*blocks)
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(filters * 2 * steps, network['fc_hidden']),
                                      nn.ReLU(), nn.Dropout(network['dropout']), nn.Linear(network['fc_hidden'], 1))
        elif model == 'cnn_lstm':
            self.decoder = FeatureCNNLSTM(
                [0.] * (2 * stem_features), [1.] * (2 * stem_features), [0.], [network['target_scale_rad_s']],
                channels=2, feature_count=stem_features, sequence_length=network['sequence_length'],
                conv_filters=network['conv_filters'], kernel_time=network['kernel_time'],
                lstm_layers=network['lstm_layers'], lstm_hidden=network['lstm_hidden'],
                fc_hidden=network['fc_hidden'], dropout=network['dropout'],
            )
        else:
            raise ValueError(f'Unknown waveform control: {model}')

    def forward(self, emg):
        pooled = self.token_pool(self.waveform_features(emg))
        features = pooled.unflatten(1, (2, -1)).transpose(1, 2).contiguous()
        if self.model == 'cnn_lstm':
            return self.decoder(features)
        return self.head(self.convolutions(features)) * self.target_scale
