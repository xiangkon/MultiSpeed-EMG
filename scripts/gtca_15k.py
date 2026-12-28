"""Four decoders on matched 15k single/mixed training budgets."""
import os
import sys
from pathlib import Path
import argparse
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.gtca_15k import train,ROOT

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run_id')
    parser.add_argument('phase',choices=['train','check','evaluate'])
    args = parser.parse_args()
    if Path(args.run_id).name!=args.run_id or args.run_id in ('','.','..'):
        parser.error('Use a run directory name')
    run = ROOT/'outputs/gtca_15k'/args.run_id
    if args.phase=='evaluate':
        from src.gtca_15k_evaluation import evaluate
        evaluate(run)
    else:
        train(run,args.phase=='check')
