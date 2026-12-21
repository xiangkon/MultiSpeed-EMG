"""Open the shared motion and EMG viewer with ULTra-MoCap defaults."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.visualization.viewer import main


if __name__ == '__main__':
    main(default_dataset='ultra')
