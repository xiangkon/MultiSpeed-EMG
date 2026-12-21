"""Evaluate existing ULTra angular-velocity models on low-speed states."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ultra_speed_decoding.low_speed_analysis import analyze
from src.ultra_speed_decoding.low_speed_figures import render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plot-run', type=Path, help='Render diagnostics for an existing analysis run')
    args = parser.parse_args()
    if args.plot_run:
        print(render(args.plot_run.resolve()), flush=True)
    else:
        run = analyze()
        print(run, flush=True)
        print(render(run), flush=True)


if __name__ == '__main__':
    main()
