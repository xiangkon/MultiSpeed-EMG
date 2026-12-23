"""Data preparation for Elbow-EMG-IMU cross-dataset evaluation."""

from .data import (
    ROOT, SPEEDS, SPLITS, VELOCITY,
    assign_fold, diagnostic_offset, extract_repeat, feature_scaler,
    h2_thresholds, load_repetitions, ols_scalers, prepare, read_json,
    run_path, write_json,
)
