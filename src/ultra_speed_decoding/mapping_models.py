"""Stage D readouts and the fixed 150/50 ms representation controls."""
import numpy as np
import torch
from torch import nn
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .additional_models import _network


class Readout(nn.Module):
    """The W200 head receives the last LSTM output before dropout."""
    def __init__(self, network):
        super().__init__()
        self.dropout = nn.Dropout(network['dropout'])
        self.hidden = nn.Linear(network['lstm_hidden'], network['fc_hidden'])
        self.output = nn.Linear(network['fc_hidden'], 1)
        self.register_buffer('y_scale', torch.tensor([network['target_scale_rad_s']]))

    def forward(self, z):
        return self.output(torch.relu(self.hidden(self.dropout(z)))) * self.y_scale


class Segment(nn.Module):
    def __init__(self, channels, kernel, hidden):
        super().__init__()
        self.conv = nn.Conv1d(6, channels, kernel, padding=kernel//2)
        self.lstm = nn.LSTM(channels, hidden, batch_first=True)

    def forward(self, rows):
        features = torch.relu(self.conv(rows.transpose(1, 2)))
        sequence, _ = self.lstm(features.transpose(1, 2).contiguous())
        return sequence[:, -1]


class SplitTD(nn.Module):
    def __init__(self, spec, network, scaler, statistics_only):
        super().__init__()
        self.cut = spec['early_rows']
        self.statistics_only = statistics_only
        self.register_buffer('x_mean', torch.tensor(scaler['mean'], dtype=torch.float32))
        self.register_buffer('x_scale', torch.tensor(scaler['scale'], dtype=torch.float32))
        self.register_buffer('y_scale', torch.tensor([network['target_scale_rad_s']]))
        self.early, self.recent = [Segment(spec['conv_channels'], spec['kernel'], h) for h in spec['hidden']]
        self.head = nn.Sequential(nn.Linear(sum(spec['hidden']) + 12, spec['fusion']), nn.ReLU(),
                                  nn.Dropout(network['dropout']), nn.Linear(spec['fusion'], 1))

    def inputs(self, x):
        rows = (x.flatten(1, 2).transpose(1, 2) - self.x_mean) / self.x_scale
        early, recent = rows[:, :self.cut], rows[:, self.cut:]
        mean = early.mean(dim=1)
        summary = torch.cat((mean, early.std(dim=1, correction=0)), dim=1)
        if self.statistics_only:
            early = mean[:, None].expand_as(early)
        return early, recent, summary

    def forward(self, x):
        early, recent, summary = self.inputs(x)
        return self.head(torch.cat((self.early(early), self.recent(recent), summary), dim=1)) * self.y_scale


def build(name, spec, network, scaler, seed):
    torch.manual_seed(seed)
    if name in spec['D']['heads']:
        model = Readout(network)
        expected = 2113
    elif name in ('E2', 'E3'):
        model = SplitTD(spec['E'], network, scaler, name == 'E2')
        expected = spec['E']['parameters']
        if abs(expected/115457 - 1) > .02:
            raise ValueError('Split model exceeds the capacity tolerance')
    else:
        model = _network(scaler['mean'], scaler['scale'], network)
        expected = 115457
    actual = sum(p.numel() for p in model.parameters())
    if actual != expected:
        raise ValueError(f'{name}: expected {expected} parameters, found {actual}')
    return model


def shuffle(x, order):
    # Per-feature normalization commutes with this permutation of whole time rows.
    cut = order.shape[1]
    index = order[:, None, None].expand(-1, 3, 2, -1)
    return torch.cat((x[..., :cut].gather(3, index), x[..., cut:]), dim=3)


def permutations(keys, settings, subject, stream, repeats):
    """A key-specific rotation of iid uniform permutations, indexed by draw and position."""
    rng = np.random.default_rng([settings['permutation_seed'], int(subject[1:]), stream])
    length = settings['early_rows']
    shape = (repeats, *keys.shape, length)
    orders = rng.permuted(np.broadcast_to(np.arange(length, dtype=np.int16), shape), axis=-1)
    return ((orders + keys[..., None]) % length).astype(np.uint8)


def ridge_readouts(folder, train, valid, z_train, z_valid, settings, endpoint):
    """Save the affine map in raw Z2 coordinates, including the fitted preprocessing."""
    slow = train['trial'] == 'slow'
    scaler = StandardScaler().fit(z_train[slow].astype(float))
    standardized = scaler.transform(z_train.astype(float))
    pca = PCA(n_components=settings['pca'], svd_solver='full').fit(standardized[slow])
    mixed_weights = np.empty(len(slow))
    for speed in np.unique(train['trial']):
        at = train['trial'] == speed
        mixed_weights[at] = slow.sum() / (3 * at.sum())
    np.testing.assert_allclose(mixed_weights.sum(), slow.sum())
    maps = {}
    for mode, weights in [('S', slow.astype(float)), ('M', mixed_weights)]:
        for target in (['signed'] if endpoint else ['signed', 'magnitude']):
            y = train['y'] if target == 'signed' else abs(train['y'])
            for dimension in (64, settings['pca']):
                for alpha in settings['alpha']:
                    x = standardized if dimension == 64 else pca.transform(standardized)
                    estimator = Ridge(alpha=alpha).fit(x, y, sample_weight=weights)
                    coef = estimator.coef_
                    bias = estimator.intercept_
                    if dimension != 64:
                        coef = coef @ pca.components_
                        bias -= coef @ pca.mean_
                    coef = coef / scaler.scale_
                    bias -= coef @ scaler.mean_
                    name = f'R-{mode}_{target}_d{dimension}_a{alpha}'
                    maps[name + '_weights'] = np.r_[coef, bias]
                    maps[name + '_prediction'] = z_valid @ coef + bias
                    if not np.isfinite(maps[name + '_prediction']).all():
                        raise ValueError(name)
    np.savez_compressed(folder/'ridge.npz', **maps, actual_rad_s=valid['y'], ik_tick=valid['tick'],
                        trial_id=valid['trial_id'], cycle_in_split=valid['cycle_in_split'],
                        constant_columns=np.flatnonzero(scaler.var_ == 0))
    return len(maps)//2
