"""Load a subject-specific compressed SS-RawSAT from an evaluated compression run."""

from pathlib import Path

import torch

from src.preprocessing.emg import sha256
from .data import read_json
from .raw_sat import build_raw_sat


def load_compressed_raw_sat(run, subject, condition, seed, *, variant='distilled', device='cpu'):
    """Return an eval-mode model mapping [batch, 2, 400] EMG to angular velocity in rad/s."""
    run = Path(run)
    manifest = read_json(run / 'manifest.json')
    if manifest['method_version'] != 'ss_rawsat_train_only_compression_v1' or manifest['status'] != 'evaluated':
        raise ValueError('Expected an evaluated SS-RawSAT compression run')
    seeds = manifest['seeds']
    if subject not in manifest['subjects'] or condition not in manifest['conditions'] or seed not in seeds:
        raise ValueError('Subject, training condition or seed is outside the run scope')
    if variant not in ('single', 'distilled', 'pair'):
        raise ValueError('Expected single, distilled or pair')

    def weights(s, name):
        folder = run/'fits'/subject/condition/f'seed_{s}'
        path = folder/name
        if sha256(path) != read_json(folder/'result.json')['files'][name]:
            raise ValueError(f'Checkpoint digest mismatch: {path}')
        return torch.load(path, map_location='cpu', weights_only=True)

    paired = variant == 'pair'
    with torch.random.fork_rng(devices=[]):
        model = build_raw_sat([0.,0.], [1.,1.], 1., 'compressed_pair' if paired else 'compressed_context')
    state = weights(seed, 'equal.pt')
    if paired:
        model.branches[0].load_state_dict(state)
        peer = seeds[(seeds.index(seed) + 1) % len(seeds)]
        model.branches[1].load_state_dict(weights(peer, 'equal.pt'))
    else:
        model.load_state_dict(state)
        if variant == 'distilled':
            model.head[-1].load_state_dict(weights(seed, 'distilled_head.pt'))
    return model.to(device).eval()
