"""Train five GTCA variants, then select on validation and audit on test cycles."""
import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.gtca_l11_study import train,ROOT

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('phase',choices=['calibrate','check','train','evaluate'])
    args = parser.parse_args()
    if Path(args.run_id).name!=args.run_id or args.run_id in ('','.','..'):
        parser.error('Expected a new run name')
    run = ROOT/'outputs/gtca_l11_models'/args.run_id
    if args.phase=='calibrate':
        from src.gtca_crossfit import calibrate
        for name in ('bham','ultra'):
            calibrate(name,run/name/'reference',direct=True)
    elif args.phase=='evaluate':
        from src.gtca_l11_evaluation import evaluate
        evaluate(run)
    else:
        train(run,args.phase=='check')
