"""Build a versioned set of BHaM elbow viewer CSVs from paired recordings."""
import argparse
from itertools import groupby
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import shutil

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from src.preprocessing.bham import display_scale, filter_signals, settings
from src.preprocessing.emg import sha256
from src.visualization.bham import discover_bham, load_bham


def build(root):
    config = settings()
    target = root / 'processed' / config['method_version']
    paths = discover_bham(root)
    if not paths:
        raise ValueError('No complete BHaM CSV pairs')
    if target.exists():
        raise FileExistsError(f'{target} already exists. Keep existing results and use a new method version.')
    manifest = {'config': config, 'records': {}}
    with TemporaryDirectory() as tmp:
        staging = Path(tmp) / target.name
        for subject, group in groupby(paths, key=lambda p: p.parts[-4]):
            trials = [load_bham(p, use_processed=False) for p in group]
            if any(d.channels != trials[0].channels for d in trials):
                raise ValueError(f'{subject}: inconsistent muscles across speeds')
            signals = [filter_signals(d.time, np.rad2deg(np.hstack((d.angles, d.velocity))),
                                      d.raw_emg()[1], config) for d in trials]
            scale = display_scale([a[:, 2:] for a in signals])
            folder = staging / subject
            folder.mkdir(parents=True)
            for d, a in zip(trials, signals):
                out = folder / d.path.name
                header = ','.join(['time', 'Position', 'Velocity', *[c + '_uV' for c in d.channels]])
                np.savetxt(out, np.column_stack((d.time, a)), delimiter=',', header=header,
                           comments='', fmt=['%.17g'] + ['%.12g'] * a.shape[1])
                saved = np.loadtxt(out, delimiter=',', skiprows=1, ndmin=2)
                if not np.array_equal(saved[:, 0], d.time) or not np.allclose(saved[:, 1:], a, rtol=1e-10):
                    raise ValueError(f'{out}: CSV verification failed')
                manifest['records'][d.path.stem] = {
                    'source_sha256': [sha256(p) for p in d.source_files],
                    'csv_sha256': sha256(out), 'p95_uV': dict(zip(d.channels, scale.tolist()))}
            print(subject, len(trials), 'verified', flush=True)
        (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        shutil.copytree(staging, target)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=PROJECT / 'datasets/BHaM_2026')
    print(build(parser.parse_args().data.resolve()))
