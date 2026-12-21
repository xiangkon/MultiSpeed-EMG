"""Ridge and channel-count-adapted feature CNN-LSTM from Prosthetic_control."""
import numpy as np
from scipy.linalg import solve
import torch
from torch import nn
from torch.nn import functional as F


def fit_scaler(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Scaler needs a nonempty finite matrix')
    mean, scale = values.mean(axis=0), values.std(axis=0)
    constant = scale <= np.finfo(float).eps * np.maximum(1., np.abs(mean))
    return mean, np.where(constant, 1., scale), constant


def trial_weights(groups):
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1. / (len(counts) * counts[inverse])


def ridge_fit(x, y, groups, regularization):
    """Unpenalized intercept and equal total trial weights, as in the source."""
    if regularization <= 0:
        raise ValueError('Ridge regularization must be positive')
    xm, xs, xc = fit_scaler(x)
    ym, ys, yc = fit_scaler(y)
    xx, yy = (x - xm) / xs, (y - ym) / ys
    weights = trial_weights(groups)
    wx, wy = weights @ xx, weights @ yy
    centered = xx - wx
    coefficient = solve(centered.T @ (weights[:, None] * centered) + regularization * np.eye(x.shape[1]),
                        centered.T @ (weights[:, None] * (yy - wy)), assume_a='pos')
    return dict(x_mean=xm, x_scale=xs, x_constant=xc, y_mean=ym, y_scale=ys, y_constant=yc,
                coefficient=coefficient, intercept=wy - wx @ coefficient,
                regularization=np.array(regularization))


def ridge_predict(model, x):
    return (((x - model['x_mean']) / model['x_scale']) @ model['coefficient']
            + model['intercept']) * model['y_scale'] + model['y_mean']


class FeatureCNNLSTM(nn.Module):
    """Original temporal network with dynamic muscle and output counts."""
    def __init__(self, x_mean, x_scale, y_mean, y_scale, channels=12, sequence_length=20,
                 conv_filters=32, kernel_time=12, lstm_layers=3, lstm_hidden=64,
                 fc_hidden=32, dropout=.2, feature_count=6):
        super().__init__()
        if sequence_length < 4 or channels < 1 or feature_count < 1 or not 0 <= dropout < 1:
            raise ValueError('Invalid CNN-LSTM dimensions/dropout')
        self.channels, self.sequence_length = channels, sequence_length
        self.feature_count = feature_count
        for name, values in [('x_mean', x_mean), ('x_scale', x_scale), ('y_mean', y_mean), ('y_scale', y_scale)]:
            values = torch.as_tensor(values, dtype=torch.float32).clone()
            expected = feature_count * channels if name.startswith('x_') else len(y_mean)
            if (values.shape != (expected,) or not torch.isfinite(values).all()
                    or (name.endswith('scale') and not torch.all(values > 0))):
                raise ValueError(f'Invalid model scaler: {name}')
            self.register_buffer(name, values)
        self.kernel_time = kernel_time
        self.conv1 = nn.Conv2d(feature_count, conv_filters, (1, kernel_time))
        self.conv2 = nn.Conv2d(conv_filters, conv_filters, (1, kernel_time))
        self.pool = nn.MaxPool2d((1, 2), stride=(1, 2))
        self.lstm = nn.LSTM(conv_filters * channels, lstm_hidden, num_layers=lstm_layers,
                            batch_first=True, dropout=0., bidirectional=False)
        self.dropout = nn.Dropout(dropout)
        self.hidden = nn.Linear(lstm_hidden, fc_hidden)
        self.output = nn.Linear(fc_hidden, len(y_mean))

    def forward(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (self.feature_count, self.channels, self.sequence_length):
            raise ValueError('Expected [batch, features, channels, sequence_length]')
        x = ((x - self.x_mean.view(1, self.feature_count, self.channels, 1))
             / self.x_scale.view(1, self.feature_count, self.channels, 1))
        left = (self.kernel_time - 1) // 2
        padding = (left, self.kernel_time - 1 - left, 0, 0)
        x = self.pool(F.relu(self.conv1(F.pad(x, padding))))
        x = self.pool(F.relu(self.conv2(F.pad(x, padding))))
        sequence, _ = self.lstm(x.permute(0, 3, 1, 2).contiguous().flatten(2))
        result = self.output(F.relu(self.hidden(self.dropout(sequence[:, -1]))))
        return result * self.y_scale + self.y_mean
