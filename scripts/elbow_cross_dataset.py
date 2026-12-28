"""Prepare node-2 Elbow-EMG-IMU folds and launch baseline training."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

from src.elbow_cross_dataset import prepare, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    node2 = commands.add_parser('prepare')
    node2.add_argument('--config', type=Path,
                       default=ROOT / 'configs' / 'elbow_cross_dataset' / 'node2_0kg.json')
    node2.add_argument('--output', type=Path)
    node2.add_argument('--processed', type=Path)
    node2.add_argument('--repetition-index', type=Path)
    plan = commands.add_parser('plan')
    plan.add_argument('--manifest', type=Path, required=True)
    train = commands.add_parser('train')
    train.add_argument('--manifest', type=Path, required=True)
    train.add_argument('--exploratory', action='store_true',
                       help='Train and validate with candidate labels in a separate output directory.')
    evaluation = commands.add_parser('evaluate')
    evaluation.add_argument('--run', type=Path, required=True)
    stage = commands.add_parser('first-stage', help='Evaluate phase-one models on the exploratory 0 kg folds')
    stage.add_argument('run_id')
    stage.add_argument('--gtca', action='store_true',
                       help='Train only GTCA-Net on the archived first-stage waveform folds.')
    stage.add_argument('--workers', type=int, choices=range(1,7), default=3)
    stage.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.command == 'prepare':
        print(prepare(args.config, args.output, args.processed, args.repetition_index))
    elif args.command == 'plan':
        from src.elbow_cross_dataset.training import training_plan
        print(json.dumps(training_plan(read_json(args.manifest)), indent=2))
    elif args.command == 'train':
        from src.elbow_cross_dataset.training import train_models
        print(train_models(args.manifest, exploratory=args.exploratory))
    elif args.command == 'first-stage':
        if Path(args.run_id).name != args.run_id or args.run_id == '..':
            parser.error('run_id must be a directory name')
        from src.elbow_cross_dataset.first_stage import run_study
        config = 'gtca_0kg.json' if args.gtca else 'first_stage_0kg.json'
        output = run_study(ROOT/'configs/elbow_cross_dataset'/config,args.run_id,args.workers,check=args.check)
        if output is not None:
            print(output)
    else:
        from src.elbow_cross_dataset.evaluation import evaluate
        print(evaluate(args.run))


if __name__ == '__main__':
    main()
