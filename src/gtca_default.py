"""Shared definition of the default GTCA-Net mixed-speed objective."""
import json
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1]/'configs/gtca_default.json'
DEFAULTS = json.loads(CONFIG.read_text(encoding='utf-8'))
DEFAULT_LOSS = DEFAULTS['default_mixed_loss']
if DEFAULT_LOSS != 'max_mean_relative_rmse' or DEFAULTS['model'] != 'c08_terminal_attention':
    raise ValueError('Unsupported GTCA model or mixed objective')

# Only frozen manifests, checkpoint filenames and CSV rows use this identifier.
ARCHIVE_KEY = 'L13'


def archived_loss(key):
    return DEFAULT_LOSS if key == ARCHIVE_KEY else key


def combine_relative_rmse(relative):
    """Combine the worst and arithmetic mean of the speed-wise relative errors."""
    return (relative.amax() + relative.mean()) * 0.5


def max_mean_relative_rmse(group_mse, reference_rmse):
    """One MSE and one fixed, training-only cross-fit RMSE per speed."""
    if group_mse.ndim != 1 or group_mse.shape != reference_rmse.shape or not group_mse.numel():
        raise ValueError('Expected matching speed vectors')
    return combine_relative_rmse(group_mse.sqrt() / reference_rmse)
