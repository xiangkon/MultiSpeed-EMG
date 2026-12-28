"""Paired mixed-speed Pyramid-GTCA loss comparison."""
import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pyramid_losses import ROOT, train

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('phase', choices=['train', 'evaluate'])
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in ('', '.', '..'):
        parser.error('Expected a run name')
    run = ROOT/'outputs/pyramid_losses'/args.run_id
    if args.phase == 'train':
        train(run)
    else:
        from src.pyramid_loss_evaluation import evaluate
        evaluate(run)
