"""Record proposed elbow ranges in dataset config and export per-subject review PNGs."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.preprocessing.ultra_motion_ranges import extract_ranges


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/ULTra-MoCap')
    parser.add_argument('--config', type=Path,
                        help='Dataset config (default: <data>/dataset_config.json)')
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'outputs/ULTra-MoCap/motion_ranges/elbow_flexion',
                        help='Review figure directory; one PNG per included subject')
    parser.add_argument('--check-only', action='store_true', help='Compute/validate ranges without writing')
    parser.add_argument('--plot-only', action='store_true', help='Render saved frame selections without redetecting or changing config')
    parser.add_argument('--overwrite-figures', action='store_true', help='Replace matching PNGs explicitly')
    args = parser.parse_args(argv)
    try:
        section = extract_ranges(args.data, args.config or args.data / 'dataset_config.json', args.output,
                                 check_only=args.check_only, plot_only=args.plot_only,
                                 overwrite_figures=args.overwrite_figures)
        trials = sum(len(v['trials']) for v in section['subjects'].values())
        print(f'{len(section["subjects"])} subjects / {trials} trials; '
              f'{"validation only" if args.check_only else "review figures saved"}.', flush=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
