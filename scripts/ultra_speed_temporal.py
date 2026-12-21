"""Screen temporal readouts on validation cycles and evaluate the selected architecture."""

import argparse
import csv
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from src.ultra_speed_decoding.raw_sat_study import (
    CONFIG, SPEEDS, baseline_context, cache_training, configured_path, held_out,
    locate_archived_fit, read_json, sha256, train_job, write_json,
)


def validation_rmse(folder):
    result = read_json(folder / "result.json")
    with (folder / "training.csv").open(newline="") as stream:
        selected = next(row for row in csv.DictReader(stream) if int(row["step"]) == result["selected_step"])
    return np.sqrt([float(selected[f"validation_{s}_mse"]) for s in SPEEDS])


def main(run_id, lagged_query=False):
    spec = read_json(CONFIG.with_name("raw_sat_temporal.json"))
    if lagged_query:
        spec.update(method_version="ss_rawsat_lagged_query_v1", variants=["lagged_query"])
    base = read_json(CONFIG.with_name(spec["reference_config"]))
    baseline = configured_path(base["baseline_study"])
    dataset, data, configs = baseline_context(baseline)
    jobs = read_json(baseline)["jobs"]
    ref = configured_path(spec["reference_run"])
    reference_manifest = read_json(ref / "manifest.json")
    run = configured_path(spec["output_root"]) / run_id
    run.mkdir(parents=True, exist_ok=False)
    manifest = dict(config=spec, baseline_sha256=sha256(baseline), dataset_manifest=str(dataset),
                    dataset_sha256=sha256(dataset), subjects=data["subjects"], training_configs=configs,
                    reference_manifest_sha256=sha256(ref / "manifest.json"), status="screening",
                    device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    selection="lowest mean of three validation RMSE ratios to paired baseline, seed 0 mixed",
                    code={p.name:sha256(p) for p in (Path(__file__), CONFIG.parents[2] /
                          "src/ultra_speed_decoding/raw_sat.py", CONFIG.parents[2] /
                          "src/ultra_speed_decoding/raw_sat_study.py")})
    write_json(run / "manifest.json", manifest)
    seed = spec["screen_seed"]
    ratios = {}
    with TemporaryDirectory(prefix="ss_rawsat_") as directory:
        cache = Path(directory)
        cache_training(cache, dataset, data)

        def fit(variant, person, condition, selected_seed):
            options = dict(ablation=variant, variance_floor_uv2=base["variance_floor_uv2"],
                           mse_reference=base["mse_reference"], trial_loss=dict(
                               name="scale_normalized_mse", **base["trial_losses"]["scale_normalized_mse"]))
            job = person, condition, selected_seed
            train_job(run / variant, cache / f"{person}.npz", job, options,
                      configs[condition], jobs[f"{person}/{condition}"])

        for variant in spec["variants"]:
            scores, references = [], []
            for person in data["subjects"]:
                fit(variant, person, "mixed", seed)
                part = Path("fits") / person / "mixed" / f"seed_{seed}"
                scores.append(validation_rmse(run / variant / part))
                source = locate_archived_fit(ref, reference_manifest, part)
                references.append(validation_rmse(source / part))
                print(variant, person, "validation RMSE", scores[-1], flush=True)
            ratios[variant] = (np.mean(scores, axis=0) / np.mean(references, axis=0)).tolist()
        winner = min(ratios, key=lambda v: np.mean(ratios[v]))
        if lagged_query and np.mean(ratios[winner]) >= 1:
            manifest.update(status="screened_out", validation_rmse_ratios=ratios)
            write_json(run / "manifest.json", manifest)
            print("Validation screen did not improve on baseline", ratios, flush=True)
            return
        manifest.update(status="confirming", selected=winner, validation_rmse_ratios=ratios)
        write_json(run / "manifest.json", manifest)
        print("Validation selection", winner, ratios, flush=True)
        for person in data["subjects"]:
            for condition in base["conditions"]:
                for selected_seed in spec["confirmation_seeds"]:
                    fit(winner, person, condition, selected_seed)
            print("Confirmed", person, flush=True)
    held_out(run / winner, dataset, data, base["conditions"], spec["confirmation_seeds"],
             model_label=winner, ablation=winner)
    manifest.update(status="evaluated")
    write_json(run / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--lagged-query", action="store_true",
                        help="Screen four ordered subwindow means plus the terminal attention path")
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in ("", ".."):
        parser.error("run_id must be a directory name")
    main(args.run_id, args.lagged_query)
