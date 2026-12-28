"""Launch the approved BHaM matrix, or resume its missing checkpoints."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.bham_speed_decoding.study import CONFIG, train, evaluate, check, torch


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text())
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    if args.check:
        check(cfg)
    else:
        evaluate(train(cfg, args.resume),cfg)
