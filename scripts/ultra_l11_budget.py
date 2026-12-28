import os
import sys
import argparse
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.ultra_speed_decoding.l11_budget import ROOT,train

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run_id')
    parser.add_argument('phase',choices=['check','train','evaluate','export-a0'])
    args = parser.parse_args()
    if Path(args.run_id).name!=args.run_id or args.run_id in ('','.','..'):
        parser.error('Expected a run directory name')
    run = ROOT/'outputs/ULTra-MoCap/speed_decoding/experiments/l11_budget'/args.run_id
    if args.phase=='export-a0':
        from src.ultra_speed_decoding.l11_budget_evaluation import export_a0
        export_a0(run)
    elif args.phase=='evaluate':
        from src.ultra_speed_decoding.l11_budget_evaluation import evaluate
        evaluate(run)
    else:
        train(run,args.phase=='check')
