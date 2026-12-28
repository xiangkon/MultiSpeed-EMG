"""Fit missing BHaM GTCA losses; evaluate after validation selection."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.bham_speed_decoding.losses import run_training

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',type=Path)
    args = parser.parse_args()
    run = run_training(args.resume)
    from src.bham_speed_decoding.loss_evaluation import evaluate
    evaluate(run)
