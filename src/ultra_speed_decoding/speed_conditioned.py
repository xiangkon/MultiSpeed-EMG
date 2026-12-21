"""Known trial-speed conditioning for the ULTra three-feature CNN-LSTM."""
import torch
from torch import nn
from torch.nn import functional as F

from src.motion_decoding.models import FeatureCNNLSTM
from .data import SPEEDS

SPEED_LABELS = dict(zip(SPEEDS, ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))))


def speed_labels(speed, x):
    return x.new_tensor(SPEED_LABELS[speed]).expand(x.shape[0], -1)


class SpeedConditionedCNNLSTM(FeatureCNNLSTM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hidden = nn.Linear(self.hidden.in_features + len(SPEEDS), self.hidden.out_features)

    def forward(self, x, speed_label):
        if x.ndim != 4 or tuple(x.shape[1:]) != (self.feature_count, self.channels, self.sequence_length):
            raise ValueError('Expected [batch, features, channels, sequence_length]')
        if speed_label.shape != (x.shape[0], len(SPEEDS)):
            raise ValueError('Expected one trial-speed label per EMG window')
        # Keep the encoder numerically aligned to the archived FeatureCNNLSTM.
        x = ((x - self.x_mean.view(1, self.feature_count, self.channels, 1))
             / self.x_scale.view(1, self.feature_count, self.channels, 1))
        left = (self.kernel_time - 1) // 2
        padding = (left, self.kernel_time - 1 - left, 0, 0)
        x = self.pool(F.relu(self.conv1(F.pad(x, padding))))
        x = self.pool(F.relu(self.conv2(F.pad(x, padding))))
        sequence, _ = self.lstm(x.permute(0, 3, 1, 2).contiguous().flatten(2))
        h = self.dropout(sequence[:, -1])
        z = torch.cat((h, speed_label.to(h)), dim=-1)
        result = self.output(F.relu(self.hidden(z)))
        return result * self.y_scale + self.y_mean
