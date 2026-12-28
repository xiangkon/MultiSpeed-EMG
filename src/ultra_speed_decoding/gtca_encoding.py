"""GTCA controls for the two temporal blocks and for all-window aggregation."""

from torch import nn

from .data import ROOT, configured_path, read_json, sha256
from .gtca_ablation_models import build_gtca_ablation
from .raw_sat import build_raw_sat


def build_model(mean, scale, target_scale, ablation):
    if ablation != 'gtca_no_blocks':
        return build_gtca_ablation(mean, scale, target_scale, ablation)
    # Initialize Full first to preserve all shared weights and the RNG state.
    model = build_raw_sat(mean, scale, target_scale, 'c08_terminal_attention')
    model.blocks = nn.Identity()
    return model


def verify_references(spec, identity, options, configs, subjects):
    root = configured_path(spec['output_root']).parent
    mean = root/spec['mean_reference']
    report = root/spec['paired_reference']/'manifest.json'
    report_data = read_json(report)
    manifest = mean.parent/'manifest.json'
    saved = read_json(manifest)
    if (report_data['status'] != 'evaluated' or report_data['subjects'] != subjects
            or saved['status'] != 'evaluated' or saved['training_configs'] != configs
            or saved['subjects'] != [s for s in subjects if s != 'P05']
            or saved['training_options'][mean.name] != options['Mean']
            or saved['seeds'] != spec['seeds'] or saved['conditions'] != spec['conditions']
            or saved['identity']['dataset_sha256'] != identity['archived_dataset_sha256']
            or saved['identity']['loss_manifest_sha256'] != identity['loss_manifest_sha256']):
        raise ValueError('Readout or paired reference does not match this study')
    inputs = dict(report_data['inputs'])
    inputs[(mean/'subject_metrics.csv').relative_to(ROOT).as_posix()] = (
        saved['evaluation_files'][f'{mean.name}/subject_metrics.csv'])
    for name, digest in inputs.items():
        if sha256(configured_path(name)) != digest:
            raise ValueError(f'Archived metric file changed: {name}')
    identity.update(mean_manifest_sha256=sha256(manifest), report_sha256=sha256(report),
                    metric_inputs=inputs)
    return mean
