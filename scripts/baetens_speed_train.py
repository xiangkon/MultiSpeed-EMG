"""Run, resume or inspect the Baetens-2026 RF/BF right-knee experiment."""
import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--resume', type=Path, metavar='RUN', help='Resume an interrupted run')
    action.add_argument('--status', type=Path, metavar='RUN', help='Print progress without using CUDA')
    args = parser.parse_args(argv)
    from src.baetens_speed_decoding.runner import execute, status
    if args.status:
        status(args.status.resolve())
    else:
        execute(args.resume.resolve() if args.resume else None)


if __name__ == '__main__':
    main()
