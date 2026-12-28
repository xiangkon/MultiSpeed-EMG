"""Re-fit the first-stage waveform models with the physical target as the regression output."""

import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ultra_speed_decoding.direct_waveform import run_direct


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    run_direct(args.run_id, args.workers, check=args.check)
