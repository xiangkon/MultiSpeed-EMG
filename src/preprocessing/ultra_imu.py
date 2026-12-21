"""ULTra elbow kinematics from upper-arm S4 and forearm S3 inertial data."""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import least_squares
from scipy.signal import butter, sosfiltfilt


FS = 100
SUBFRAMES = 20


def lowpass(values, cutoff, rate=FS):
    return sosfiltfilt(butter(4, cutoff, fs=rate, output='sos'), values, axis=0)


def normalize(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)


def read_columns(path, wanted):
    with path.open(encoding='utf-8-sig') as stream:
        header = [part.strip() for part in next(stream).split(',')]
        return np.loadtxt(stream, delimiter=',', usecols=[header.index(name) for name in wanted],
                          ndmin=2)


def read_imu(path):
    fields = [f'{quantity}{axis}{sensor}' for sensor in (4, 3)
              for quantity in ('ACC', 'GYRO') for axis in 'XYZ']
    raw = read_columns(path, ['Frame', 'Sub Frame', *fields])
    frames, subframes = raw[:, :2].T
    clock = (frames - frames[0]) * SUBFRAMES + subframes
    if (not np.isfinite(raw).all() or frames[0] != round(frames[0])
            or not np.array_equal(clock, np.arange(len(raw)))
            or np.any((subframes < 0) | (subframes >= SUBFRAMES) | (subframes != np.floor(subframes)))
            or len(raw) % SUBFRAMES):
        raise ValueError(f'Invalid IMU frame clock: {path}')
    return frames[::SUBFRAMES], raw[:, 2:].reshape(-1, SUBFRAMES, 12)


def resample_imu(values):
    # Filter the exported 2 kHz grid before taking the synchronized 100 Hz samples.
    signals = lowpass(values.reshape(-1, 12), 20, FS * SUBFRAMES)[::SUBFRAMES].reshape(-1, 2, 6)
    return signals[:, :, :3] / 1000, np.deg2rad(signals[:, :, 3:])


def gyro_bias(acceleration, gyro, stop_limit):
    window = FS // 2
    candidates = []
    for stop in range(window, stop_limit + 1, FS // 10):
        a, g = acceleration[stop-window:stop], gyro[stop-window:stop]
        score = np.max(np.linalg.norm(g, axis=2).mean(axis=0))
        if np.max(np.linalg.norm(a.std(axis=0), axis=1)) < .20 and score < .35:
            candidates.append((score, stop))
    if not candidates:
        return np.zeros((2, 3)), None
    _, stop = min(candidates)
    return np.median(gyro[stop-window:stop], axis=0), stop-window


def hinge_axes(gyro, acceleration, calibration):
    # A hinge has equal perpendicular angular speed and equal signed gravity
    # projection in both sensor coordinate systems.
    g = gyro[calibration][::3]
    a = acceleration[calibration][::3]
    gravity = normalize(a)
    norm = np.linalg.norm(a, axis=2)
    gravity_weight = 1 / (1 + np.max(np.abs(norm - 9.81), axis=1)**2)
    _, _, basis = np.linalg.svd(g[:, 1], full_matrices=False)
    forearm_guess = basis[0]
    arm_guess = normalize(np.linalg.lstsq(
        gravity[:, 0] * gravity_weight[:, None],
        (gravity[:, 1] @ forearm_guess) * gravity_weight, rcond=None)[0])

    def residual(values):
        axes = normalize(values.reshape(2, 3))
        perpendicular = np.linalg.norm(np.cross(g, axes), axis=2)
        axial_gravity = np.sum(gravity * axes, axis=2)
        return np.r_[perpendicular[:, 0] - perpendicular[:, 1],
                     2 * gravity_weight * (axial_gravity[:, 0] - axial_gravity[:, 1]),
                     4 * (np.linalg.norm(values.reshape(2, 3), axis=1) - 1)]

    starts = [arm_guess, -arm_guess, *np.eye(3), *-np.eye(3)]
    fits = [least_squares(residual, np.r_[start, forearm_guess],
                         loss='soft_l1', f_scale=.15, max_nfev=100) for start in starts]
    return normalize(min(fits, key=lambda fit: fit.cost).x.reshape(2, 3))


def relative_angle(gyro, gravity, axes, initialization):
    projected = np.sum(gyro * axes, axis=2)
    integrated = cumulative_trapezoid(projected[:, 1] - projected[:, 0], dx=1/FS, initial=0)
    reference = normalize(np.cross(axes, np.eye(3)[np.argmin(abs(axes), axis=1)]))
    quadrature = np.cross(axes, reference)
    real = np.sum(gravity * reference, axis=2)
    imag = np.sum(gravity * quadrature, axis=2)
    inclination = np.arctan2(imag, real)
    gravity_angle = inclination[:, 0] - inclination[:, 1]
    radius = np.hypot(real, imag)
    norm_error = np.max(abs(np.linalg.norm(gravity, axis=2) - 9.81), axis=1)
    reliability = np.clip((radius.min(axis=1)-2)/4, 0, 1) / (1 + norm_error**2)
    usable = np.arange(len(gyro))[initialization]
    usable = usable[reliability[usable] > .3]
    correction = np.zeros(len(integrated))
    if usable.size:
        offset = np.angle(np.mean(np.exp(1j * (gravity_angle[usable] - integrated[usable]))))
        for i in range(1, len(correction)):
            error = gravity_angle[i] - integrated[i] - correction[i-1] - offset
            correction[i] = correction[i-1] + .005 * reliability[i] * np.arctan2(
                np.sin(error), np.cos(error))
    return lowpass(np.rad2deg(integrated + correction), 3), bool(usable.size)


def flexion_sign(angle, start, stop):
    excursion = angle[start:stop] - angle[start]
    direction = np.sign(excursion[np.argmax(np.abs(excursion))])
    if not direction:
        raise ValueError('Cannot determine flexion polarity from first cycle')
    return direction
