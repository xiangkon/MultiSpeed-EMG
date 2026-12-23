"""Remove both gated channel residual branches after initializing the full GTCA-Net."""

from torch import nn

from .raw_sat import build_raw_sat


def build_no_channel(mean, scale, target_scale, ablation):
    if ablation != 'gtca_no_channel':
        raise ValueError(ablation)
    model = build_raw_sat(mean, scale, target_scale, 'c08_terminal_attention')
    for block in model.blocks:
        block.channel = None
        block.channel_norm = nn.Identity()
    return model
