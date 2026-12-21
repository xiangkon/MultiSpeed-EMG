"""Scale each subject's complete elbow envelopes by per-channel pooled P95."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from preprocessing.ultra_normalization import normalize_elbow


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/ULTra-MoCap',
                        help='Dataset root; explicit relative paths use current working directory')
    parser.add_argument('--config', type=Path,
                        default=ROOT / 'configs/preprocessing/ultra_emg_p95.json')
    parser.add_argument('--check-only', action='store_true',
                        help='Validate inputs, fit and print P95; do not write output files')
    args = parser.parse_args(argv)
    try:
        config = json.loads(args.config.read_text(encoding='utf-8-sig'))
        result = normalize_elbow(args.data, config, check_only=args.check_only)
        action = 'Validated' if args.check_only else 'Normalized'
        print(f'{action}: {len(result["subjects"])} subjects, {len(result["files"])} trials; '
              'all complete elbow trials pooled per subject/channel; no clipping.', flush=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
