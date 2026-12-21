"""Six trailing EMG features adapted from Prosthetic_control/features.py."""
import numpy as np

FEATURES = ('RMS', 'MAV', 'WL', 'DLD', 'RSM4', 'WAMP')


def extract_amplitude_features(signal, starts, window):
    """RMS/MAV/WL in feature-major order; no fitted threshold required."""
    signal = np.asarray(signal, dtype=np.float64)
    starts = np.asarray(starts, dtype=np.int64)
    if (signal.ndim != 2 or starts.ndim != 1 or window < 2 or np.any(starts < 0)
            or np.any(starts + window > len(signal)) or not np.isfinite(signal).all()):
        raise ValueError('Invalid amplitude feature input')
    def sums(values):
        return np.vstack([np.zeros((1, signal.shape[1])), np.cumsum(values, axis=0)])
    stops = starts + window
    squares, absolute, variation = sums(signal*signal), sums(np.abs(signal)), sums(np.abs(np.diff(signal, axis=0)))
    return np.column_stack([np.sqrt(np.maximum(0, (squares[stops]-squares[starts])/window)),
                            (absolute[stops]-absolute[starts])/window,
                            np.maximum(0, variation[stops-1]-variation[starts])])


def extract_features(signal, starts, window, wamp_threshold, epsilon=1e-12):
    """Feature-major/channel-minor order; WAMP threshold has input amplitude units."""
    signal = np.asarray(signal, dtype=np.float64)
    starts = np.asarray(starts, dtype=np.int64)
    threshold = np.asarray(wamp_threshold, dtype=np.float64)
    if (signal.ndim != 2 or starts.ndim != 1 or window < 3
            or np.any(starts < 0) or np.any(starts + window > len(signal))
            or threshold.shape != (signal.shape[1],) or np.any(threshold <= 0)
            or not np.isfinite(threshold).all() or not np.isfinite(signal).all()
            or not np.isfinite(epsilon) or epsilon <= 0):
        raise ValueError('Invalid feature input or parameters')
    stops = starts + window
    def sums(values):
        return np.vstack([np.zeros((1, signal.shape[1])), np.cumsum(values, axis=0)])
    sq = sums(signal * signal)
    absolute = sums(np.abs(signal))
    difference = np.abs(np.diff(signal, axis=0))
    variation = sums(difference)
    log_difference = sums(np.log(np.maximum(difference, epsilon)))
    second_difference = sums(np.diff(signal, n=2, axis=0) ** 2)
    counts = sums(difference > threshold)
    result = np.column_stack([
        np.sqrt(np.maximum(0, (sq[stops] - sq[starts]) / window)),
        (absolute[stops] - absolute[starts]) / window,
        np.maximum(0, variation[stops - 1] - variation[starts]),
        np.exp((log_difference[stops - 1] - log_difference[starts]) / (window - 1)),
        np.sqrt(np.maximum(0, second_difference[stops - 2] - second_difference[starts])),
        counts[stops - 1] - counts[starts],
    ])
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite feature output')
    return result
