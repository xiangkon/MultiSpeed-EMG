"""GTCA-Net structural controls for the three-speed study."""

import torch
from torch import nn

from .raw_sat import build_raw_sat
from .temporal_components import CANDIDATES, ComponentTemporalModel


class JointStemGTCA(ComponentTemporalModel):
    """A1 replaces the two muscle branches after initializing the shared layers."""

    def __init__(self, mean, scale, target_scale):
        super().__init__(mean, scale, target_scale, **CANDIDATES['c08_terminal_attention'])
        with torch.random.fork_rng(devices=[]):
            self.muscle_stems = nn.Sequential(
                nn.Conv1d(2, 16, 9, padding=4), nn.LeakyReLU(0.3), nn.MaxPool1d(4))

    def waveform_features(self, emg):
        return self.muscle_stems(self.normalize_waveform(emg))


class MeanReadout(nn.Module):
    def forward(self, sequence):
        return sequence.mean(dim=1)


class LastReadout(nn.Module):
    def forward(self, sequence):
        return sequence[:, -1, :]


def build_gtca_ablation(mean, scale, target_scale, ablation):
    """Build all structural controls, including the original c07 fixed readout."""
    if ablation == 'gtca_a1_joint_stem':
        return JointStemGTCA(mean, scale, target_scale)
    readouts = {'gtca_a4b_mean': MeanReadout, 'gtca_a4c_last': LastReadout}
    if ablation not in ('gtca_a2_pointwise', 'gtca_a3_mlp192') and ablation not in readouts:
        return build_raw_sat(mean, scale, target_scale, ablation)

    model = build_raw_sat(mean, scale, target_scale, 'c08_terminal_attention')
    if ablation in readouts:
        model.readout = readouts[ablation]()
        return model

    # Preserve the initialization of every shared layer and the CPU training RNG.
    with torch.random.fork_rng(devices=[]):
        for block in model.blocks:
            if ablation == 'gtca_a2_pointwise':
                block.mixing = nn.Conv1d(64, 64, 1, groups=64)
            else:
                block.channel.gated = False
                block.channel.input = nn.Linear(64, 192)
                block.channel.output = nn.Linear(192, 64)
    return model
