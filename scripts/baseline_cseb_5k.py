"""Fit and evaluate CSEB waveform controls and the BHaM MLP on the frozen 5k splits."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baseline_cseb import MODELS, run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New or unfinished study directory')
    parser.add_argument('dataset', choices=MODELS)
    args = parser.parse_args()
    run(args.output.resolve(), args.dataset)
