"""Complete or resume the direct-output BHaM baseline grid."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gtca_baseline_5k import run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New or unfinished run directory")
    run(parser.parse_args().output.resolve())
