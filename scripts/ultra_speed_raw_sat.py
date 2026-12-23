"""Train RawSAT or a waveform baseline on the frozen ULTra speed matrix."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ultra_speed_decoding.raw_sat_study import CONFIG, study
from src.ultra_speed_decoding.raw_waveform_controls import WAVEFORM_MODELS


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('--legacy-11', action='store_true', help='Reproduce the original 11-person study')
    parser.add_argument('--workers', type=int, choices=range(1, 7), default=3)
    parser.add_argument('--check', action='store_true', help='Run short single-speed and mixed fits in temporary storage')
    parser.add_argument('--waveform-model', choices=WAVEFORM_MODELS, help='Use a waveform baseline in place of RawSAT')
    args = parser.parse_args()
    if args.run_id in ('', '.', '..') or Path(args.run_id).name != args.run_id:
        parser.error('run_id must be a directory name')
    config = CONFIG.with_name('raw_waveform_controls.json') if args.waveform_model else CONFIG
    study(args.run_id, args.workers, check=args.check, config=config, waveform_model=args.waveform_model,
          legacy_11=args.legacy_11)
