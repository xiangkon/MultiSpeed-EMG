"""Run the default 5,000-step GTCA-Net mixed-speed experiment for BHaM."""
import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gtca_default_training import run_default

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('phase', nargs='?', choices=['train','evaluate','all'], default='all')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    run_default('bham', args.run_id, args.check, args.phase)
