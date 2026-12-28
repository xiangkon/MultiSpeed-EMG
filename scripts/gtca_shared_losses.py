"""Paired two-dataset GTCA loss study, with explicit resumable phases."""
import os
import argparse
import sys
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.gtca_crossfit import calibrate, ROOT

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('phase',choices=['calibrate','train','evaluate','check'])
    args = parser.parse_args()
    if Path(args.run_id).name!=args.run_id or args.run_id in ('','.','..'):
        parser.error('Use a new directory name')
    root = ROOT/'outputs/gtca_shared_losses'/args.run_id
    for name in ('bham','ultra'):
        if args.phase=='calibrate':
            calibrate(name,root/name/'reference')
        elif args.phase=='evaluate':
            from src.gtca_shared_evaluation import evaluate
            evaluate(name,root/name)
        else:
            from src.gtca_shared_training import train
            train(name,root/name,check=args.phase=='check')
