"""Pair 5,000-step MSE and default GTCA fits with single-speed controls."""
import argparse
import os
from pathlib import Path
import sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.gtca_mse_comparison import compare, ROOT

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run_id')
    args = parser.parse_args()
    if Path(args.run_id).name!=args.run_id or args.run_id in ('','.','..'):
        parser.error('Use a run name')
    compare(ROOT/'outputs/gtca_mse_comparison'/args.run_id)
