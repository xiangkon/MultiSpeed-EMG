"""Run the ULTra angle-decoding study from any working directory."""
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '1'

from src.ultra_angle_decoding.cli import main

if __name__ == '__main__':
    main()
