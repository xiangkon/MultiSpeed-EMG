"""Fixed RF/BF inputs and original ULTra first-stage networks for K2MUSE."""
import json
from pathlib import Path

import numpy as np

from . import models

ROOT = Path(__file__).resolve().parents[2]
ULTRA_CONFIG = ROOT/'configs/ultra_speed_decoding/experiments/training_speed/mixed'
FIVE = ('RF', 'VL', 'VM', 'BF', 'ST')
TWO = ('RF', 'BF')
PARAMETERS = {'gtca': 62341, 'cnn_lstm': 117537, 'cnn': 62817, 'mlp': 2561}
ARCHITECTURES = {
    'gtca': '双路独立卷积，16→48 融合，两个 64 维门控时序块，窗末查询全窗注意力，32 维回归头',
    'cnn_lstm': '双路独立卷积，两层 32 核时间卷积，三层 64 维 LSTM，32 维回归头',
    'cnn': '双路独立卷积，32→64→32 核时间卷积，展平 320 维，32 维回归头',
    'mlp': '每路 RMS、MAV、WL，6→64→32→1',
}


def select_inputs(data, channels):
    """Filter both representations on the same muscle axis before fitting statistics."""
    channels = tuple(channels)
    if channels == FIVE:
        return data
    if channels != TWO:
        raise ValueError(f'Unknown Trial01 input set {channels}')
    indices = [FIVE.index(c) for c in TWO]
    cols = [5*f+i for f in range(3) for i in indices]
    result = {}
    for split, speeds in data.items():
        result[split] = {}
        for speed, block in speeds.items():
            if block['x'].shape[1:] != (5,400) or block['features'].shape[1:] != (15,):
                raise ValueError('Expected original five-muscle windows before selection')
            result[split][speed] = dict(block, x=np.take(block['x'], indices, axis=1),
                                       features=np.take(block['features'], cols, axis=1))
    return result


def source_files():
    ultra = ROOT/'src/ultra_speed_decoding'
    return [*(ULTRA_CONFIG/f'{n}.json' for n in ('cnn_expand','cnn_lstm','mlp')),
            *(ultra/f'{n}.py' for n in ('raw_sat','gtca_net','raw_waveform_controls',
                                        'control_models','training'))]


def build_model(name, channels=FIVE):
    """Scaling is external and common to both runs. Keep original ULTra layer sizes."""
    if tuple(channels) == FIVE:
        return models.build_model(name)
    if tuple(channels) != TWO or name not in PARAMETERS:
        raise ValueError(f'Invalid original network selection: {name}, {channels}')
    from src.ultra_speed_decoding.gtca_net import GTCANet
    from src.ultra_speed_decoding.raw_waveform_controls import WaveformControl
    from src.ultra_speed_decoding.training import SpeedMLP

    if name == 'gtca':
        net = GTCANet(target_scale=1.)
    else:
        kind = 'cnn_expand' if name == 'cnn' else name
        path = ULTRA_CONFIG/f'{kind}.json'
        network = json.loads(path.read_text(encoding='utf-8-sig'))['network']
        network['target_scale_rad_s'] = 1.
        if kind == 'mlp':
            net = SpeedMLP([0.]*6, [1.]*6, network)
        else:
            net = WaveformControl([0.]*2, [1.]*2, network, kind)
    if sum(p.numel() for p in net.parameters()) != PARAMETERS[name]:
        raise ValueError(f'Unexpected ULTra network size for {name}')
    return net
