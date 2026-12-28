"""Run the two adaptive BHaM decoders and their paired GTCA comparison."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.bham_speed_decoding.adaptive_training import train

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--mse',action='store_true',help='Replace L4 with batch MSE and reuse the single-speed fits')
    args = parser.parse_args()
    run = train(args.resume,mse=args.mse)
    from src.bham_speed_decoding.adaptive_evaluation import evaluate
    evaluate(run)
