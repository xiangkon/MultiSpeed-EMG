"""Combined A1+A2 structural control."""
import torch
from torch import nn

from .gtca_ablation_models import JointStemGTCA


def build_combined(mean, scale, target_scale, ablation):
    if ablation != 'gtca_joint_pointwise':
        raise ValueError(ablation)
    model = JointStemGTCA(mean, scale, target_scale)
    # Match A2 initialization and leave the training RNG unchanged.
    with torch.random.fork_rng(devices=[]):
        for block in model.blocks:
            block.mixing = nn.Conv1d(64, 64, 1, groups=64)
    return model
