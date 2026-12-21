"""GTCA-Net structural controls for the three-speed study."""

import torch
from torch import nn

from .raw_sat import build_raw_sat


def build_gtca_ablation(mean, scale, target_scale, ablation):
    """Initialize A2/A3 from a fresh c08 model. A4 uses the existing c07 builder."""
    if ablation not in ('gtca_a2_pointwise', 'gtca_a3_mlp192'):
        return build_raw_sat(mean, scale, target_scale, ablation)

    model = build_raw_sat(mean, scale, target_scale, 'c08_terminal_attention')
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
