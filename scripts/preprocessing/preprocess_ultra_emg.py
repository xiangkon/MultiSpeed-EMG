"""Extract 2000 Hz ULTra-MoCap EMG envelopes using the project filter pipeline."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from preprocessing.ultra_emg import (output_paths, process_trial, read_emg,
                                     select_inputs, validate_config)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/ULTra-MoCap',
                        help='Input dataset root (default: project datasets/ULTra-MoCap)')
    parser.add_argument('--config', type=Path,
                        default=ROOT / 'configs/preprocessing/ultra_emg.json')
    parser.add_argument('--output', type=Path,
                        help='Derived-data root (default: input dataset root); writes '
                             '<trial>_envelope.csv in uV beside raw EMG; existing files are refused')
    parser.add_argument('--subjects', nargs='+', help='Subject IDs, e.g. P01 P02; default all')
    parser.add_argument('--exercises', nargs='+', help='Exact exercise folder names; default all')
    parser.add_argument('--trials', nargs='+', help='Exact CSV stems without .csv; default all')
    parser.add_argument('--check-only', action='store_true',
                        help='Validate every selected input and report output conflicts; '
                             'do not filter, write or create directories')
    args = parser.parse_args(argv)
    try:
        config = json.loads(args.config.read_text(encoding='utf-8-sig'))
        validate_config(config)
        data = args.data.resolve()
        output = (args.output if args.output is not None else data).resolve()
        inputs = select_inputs(data, args.subjects, args.exercises, args.trials)
        targets = output_paths(data, output, inputs)
        existing = [p for p in targets if p.exists() or p.is_symlink()]
        if existing and not args.check_only:
            raise ValueError(f'{len(existing)} derived outputs already exist; use a new --output '
                             f'directory. First conflict: {existing[0]}')
        print(f"Method: {config['method_version']}; selected trials: {len(inputs)}", flush=True)
        print(f'Input: {data}\nOutput: {output}', flush=True)
        print('Normalization: none (no MVC); amplitude: V -> uV (x1000000).', flush=True)
        if args.check_only:
            print(f'Existing output conflicts: {len(existing)}; validation only, no writes.', flush=True)
        total_rows = 0
        for index, (source, target) in enumerate(zip(inputs, targets), 1):
            try:
                if args.check_only:
                    _, times, _ = read_emg(source, config)
                    rows, duration = len(times), float(times[-1])
                else:
                    rows, duration = process_trial(source, target, config)
            except (OSError, ValueError) as error:
                raise ValueError(f'{source}: {error}') from error
            total_rows += rows
            print(f'[{index}/{len(inputs)}] {source.relative_to(data).as_posix()}: '
                  f'{rows} samples, {duration:.4f} s', flush=True)
        action = 'Validated' if args.check_only else 'Processed and verified'
        print(f'{action} {len(inputs)} trials / {total_rows} samples.', flush=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
