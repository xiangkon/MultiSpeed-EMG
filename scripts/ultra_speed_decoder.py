"""Prepare, train and separately evaluate the ULTra MLP speed study."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ultra_speed_decoding.cli import main

if __name__ == '__main__':
    main()
