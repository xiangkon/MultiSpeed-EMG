"""Verify and publish one completed Baetens-2026 RF/BF run."""

import argparse
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.k2muse_speed_decoding.verification import verify
from src.baetens_speed_decoding.analysis import analyze
from src.baetens_speed_decoding.data import load_splits
from src.baetens_speed_decoding.figure import render_png
from src.baetens_speed_decoding.report import REPORTS, markdown
from src.baetens_speed_decoding.runner import CONFIG


def publish(run):
    run = Path(run).resolve()
    cfg = json.loads((run/'manifest.json').read_text(encoding='utf-8'))
    expected = json.loads(CONFIG.read_text(encoding='utf-8'))
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError('Run does not use the Baetens RF/BF protocol')
    stamp = run.name.removeprefix(cfg['method_version'] + '_')
    if not re.fullmatch(r'\d{8}_\d{6}', stamp):
        raise ValueError(f'Invalid run identifier {run.name}')
    report = REPORTS / f'Baetens-2026右膝双路跨速度肌电解码结果_{stamp}.md'
    plot = REPORTS / 'figures' / f'baetens_rf_bf_{stamp}.png'
    for path in (report, plot):
        if path.exists():
            raise FileExistsError(path)

    results = analyze(run)
    checked = verify(run, cfg, cfg['seeds'], ROOT, loader=load_splits)
    if checked != cfg['fits']:
        raise ValueError(f'Incomplete replay: {checked} fits')
    text = markdown(results, run, cfg, checked, plot.name)
    with TemporaryDirectory() as tmp:
        image = render_png(results, tmp).read_bytes()
    plot.parent.mkdir(parents=True, exist_ok=True)
    with plot.open('xb') as stream:
        stream.write(image)
    try:
        with report.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(text)
    except BaseException:
        plot.unlink(missing_ok=True)
        raise
    return report, plot


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Completed training run directory')
    for target in publish(parser.parse_args().run):
        print(target)
