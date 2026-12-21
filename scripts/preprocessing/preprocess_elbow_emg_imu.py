"""Build the versioned zero-load Elbow-EMG-IMU preprocessing dataset."""

import argparse
import json
from pathlib import Path
import shutil
import sys
from uuid import uuid4

import numpy as np
import scipy


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.preprocessing.elbow_emg_imu import (  # noqa: E402
    CHANNELS, EMG_FILTER, JOINT_ANGLE_LOWPASS, KINEMATICS_HZ, process_trial, sha256,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT / 'datasets' / 'Elbow-EMG-IMU')
    parser.add_argument('--output', type=Path, help='default: DATASET/processed/0.0kg/v3')
    args = parser.parse_args()
    dataset = args.dataset.resolve(strict=True)
    destination = args.output or dataset / 'processed' / '0.0kg' / 'v3'
    if destination.exists():
        raise FileExistsError(f'Output already exists: {destination}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        'method_version': 'elbow_emg_imu_0kg_v3',
        'nominal_load_condition': '0.0kg',
        'nominal_flexion_seconds': {'slow': 4, 'normal': 2, 'fast': 1},
        'software': {'numpy': np.__version__, 'scipy': scipy.__version__},
        'method_sha256': sha256(ROOT / 'src' / 'preprocessing' / 'elbow_emg_imu.py'),
        'emg': {
            'channels': CHANNELS, 'decode_channels_1_based': [1, 4],
            'input_unit': 'mV', 'output_unit': 'uV', 'amplitude_scale': 1000,
            'filters': EMG_FILTER, 'phase': 'zero_phase_sosfiltfilt',
            'scope': 'full_recording_for_preprocessed_export',
            'normalization': 'deferred_to_training_only_feature_standardization',
            'decode_protocol': 'refilter raw samples independently within each split',
        },
        'kinematics': {
            'sample_rate_hz': KINEMATICS_HZ,
            'angles_unit': 'deg',
            'angular_velocity_unit': 'rad/s',
            'clock': 'device row index fitted to median host arrivals in one-second bins',
            'relative_angle': 'yaw-invariant signed wrist tilt minus proximal tilt '
                              'when both gravity projection radii P05 are at least 0.2; '
                              'otherwise relative quaternion twist around a shared functional axis',
            'reference': 'neutral posture immediately before each movement',
            'smoothing_hz': 3,
            'joint_angle_lowpass': JOINT_ANGLE_LOWPASS,
            'derivative': 'Savitzky-Golay on 1 Hz filtered angles, 21 frames, order 3, '
                          '100 Hz, discard 10 samples at the ends of each valid span',
            'cycle_markers': 'from wrist motion before the additional 1 Hz lowpass',
            'status': 'candidate_sensor_mounting_and_sagittal_plane_unverified',
            'time_scope': 'NaN outside retained repetitions for local tilt and velocity',
        },
        'analysis_ready': False,
        'analysis_pending': [
            'verify relative flexion angle against mounting or an independent angle reference',
            'confirm EMG-to-IMU timing or report a lag sensitivity analysis',
            'freeze cycle splits before filter fitting and feature extraction',
        ],
        'trials': {},
    }
    # A regular sibling directory inherits the output parent's ACL on Windows.
    # Renaming a directory from inside TemporaryDirectory preserves its private ACL.
    staging = destination.parent.resolve() / f'.elbow-preprocess-{uuid4().hex}'
    staging.mkdir()
    try:
        for number in range(1, 7):
            subject = f'S{number}'
            trial = process_trial(dataset, staging, subject)
            manifest['trials'][subject] = trial
            print(f'{subject}: {trial["emg_samples"]} EMG samples, '
                  f'{trial["kinematics_samples"]} kinematic samples, '
                  f'{len(trial["cycles"])} repetitions', flush=True)
        (staging / 'manifest.json').write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
            encoding='utf-8',
        )
        if destination.exists():
            raise FileExistsError(f'Output already exists: {destination}')
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(destination)


if __name__ == '__main__':
    main()
