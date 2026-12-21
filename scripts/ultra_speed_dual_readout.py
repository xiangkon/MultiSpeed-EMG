"""Fit the missing narrow branch and score a fixed 50:50 fusion of paired fits."""

import argparse
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from src.ultra_speed_decoding.raw_sat_study import (
    CONFIG, baseline_context, cache_training, configured_path, held_out, read_json,
    sha256, train_job, write_json,
)


def main(source, run_id):
    source = Path(source).resolve()
    prior = read_json(source / "manifest.json")
    assert prior["status"] == "evaluated" and prior["selected"] == "terminal_query"
    spec = prior["config"]
    base = read_json(CONFIG.with_name(spec["reference_config"]))
    baseline = configured_path(base["baseline_study"])
    dataset, data, configs = baseline_context(baseline)
    assert sha256(dataset) == prior["dataset_sha256"] and sha256(baseline) == prior["baseline_sha256"]
    jobs = read_json(baseline)["jobs"]
    run = configured_path(spec["output_root"]) / run_id
    run.mkdir(parents=True, exist_ok=False)
    context = run / "narrow_context"
    seeds, conditions = spec["confirmation_seeds"], base["conditions"]
    manifest = dict(method_version="ss_rawsat_parallel_fusion_v1", source=str(source),
                    source_manifest_sha256=sha256(source / "manifest.json"), config=base,
                    dataset_manifest=str(dataset), dataset_sha256=sha256(dataset), seeds=seeds,
                    subjects=data["subjects"], conditions=conditions, weights=[0.5, 0.5],
                    training_configs=configs, status="training", code={p.name:sha256(p) for p in
                    (Path(__file__), CONFIG.parents[2] / "src/ultra_speed_decoding/raw_sat.py",
                     CONFIG.parents[2] / "src/ultra_speed_decoding/raw_sat_study.py")})
    write_json(run / "manifest.json", manifest)
    options = dict(ablation="narrow_context", variance_floor_uv2=base["variance_floor_uv2"],
                   mse_reference=base["mse_reference"], trial_loss=dict(name="scale_normalized_mse",
                   **base["trial_losses"]["scale_normalized_mse"]))
    reused = {}
    with TemporaryDirectory(prefix="ss_rawsat_parallel_") as directory:
        cache = Path(directory)
        cache_training(cache, dataset, data)
        for person in data["subjects"]:
            for condition in conditions:
                for seed in seeds:
                    job = person, condition, seed
                    if condition == "mixed" and seed == spec["screen_seed"]:
                        reused[job] = source / "narrow_context"
                    else:
                        train_job(context, cache / f"{person}.npz", job, options, configs[condition],
                                  jobs[f"{person}/{condition}"])
            print("Paired", person, flush=True)

    def fused_state(person, condition, seed):
        part = Path("fits") / person / condition / f"seed_{seed}"
        state = {}
        for name, folder in (("context", reused.get((person, condition, seed), context)),
                             ("terminal", source / "terminal_query")):
            weight = folder / part / "equal.pt"
            assert sha256(weight) == read_json(folder / part / "result.json")["files"]["equal.pt"]
            branch = torch.load(weight, map_location="cpu", weights_only=True)
            state.update({f"{name}.{key}": value for key, value in branch.items()})
        return state

    held_out(context, dataset, data, conditions, seeds, ablation="narrow_context", reused_fits=reused)
    held_out(run, dataset, data, conditions, seeds, ablation="dual_readout", load_state=fused_state)
    manifest.update(status="evaluated")
    write_json(run / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("run_id")
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in ("", ".."):
        parser.error("run_id must be a directory name")
    main(args.source, args.run_id)
