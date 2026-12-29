"""Train/resume, evaluate and report paired MSE structure ablations."""
import argparse
from pathlib import Path
import os
import sys
import tempfile
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')


@contextmanager
def run_lock(run_id):
    import msvcrt
    path = Path(tempfile.gettempdir()) / f'gtca_mse_structure_{run_id}.lock'
    with open(path,'a+b',opener=lambda p,flags:os.open(p,flags | os.O_TEMPORARY)) as handle:
        handle.seek(0)
        msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('phase',choices=['train','evaluate','report','all'])
    args = parser.parse_args()
    if not args.run_id or Path(args.run_id).name != args.run_id or args.run_id in ('.','..'):
        parser.error('Use a standalone run name')
    run = ROOT/'outputs/gtca_mse_structure'/args.run_id
    with run_lock(args.run_id):
        if args.phase in ('train','all') and not (run/'evaluation.json').exists():
            from src.gtca_mse_structure import train
            train(run)
        if args.phase in ('evaluate','all') and not (run/'evaluation.json').exists():
            from src.gtca_mse_structure_evaluation import evaluate
            evaluate(run)
        if args.phase in ('report','all'):
            from src.gtca_mse_structure_report import publish
            publish(run)


if __name__ == '__main__':
    main()
