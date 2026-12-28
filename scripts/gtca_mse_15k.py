"""Run the mixed MSE ablation of GTCA L11 at 15k."""
import os
from pathlib import Path
import sys
import argparse
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.gtca_mse_15k import ROOT,train

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run_id')
    args = parser.parse_args()
    if Path(args.run_id).name!=args.run_id or args.run_id in ('','.','..'):
        parser.error('Use a run name')
    run = ROOT/'outputs/gtca_15k'/args.run_id
    train(run)
    from src.gtca_mse_eval import evaluate
    evaluate(run)
