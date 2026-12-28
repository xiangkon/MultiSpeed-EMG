"""Compare direct rad/s training with the first-stage ULTra-MoCap archives."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ultra_speed_decoding.direct_report import render_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Direct training run directory')
    parser.add_argument('--output', type=Path, required=True, help='New Markdown file')
    parser.add_argument('--gtca-only', action='store_true', help='Report only the completed GTCA-Net matrix')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.suffix.lower() != '.md' or output.exists():
        parser.error('Choose an unused .md destination')
    report = render_report(args.run.resolve(), output.parent, args.gtca_only)
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(report)
    print(output)


if __name__ == '__main__':
    main()
