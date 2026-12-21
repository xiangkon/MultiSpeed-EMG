"""Compress trained SS-RawSAT feedforward layers on their original training windows."""

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from src.ultra_speed_decoding.raw_sat import build_raw_sat
from src.ultra_speed_decoding.raw_sat_study import (
    CONFIG, baseline_context, cache_training, configured_path, held_out, locate_archived_fit,
    read_json, sha256, waveform, write_json,
)
from src.ultra_speed_decoding.training import select_pools


def moments(features, targets):
    x, y = features.flatten(0, -2).double(), targets.flatten(0, -2).double()
    mx, my = x.mean(0), y.mean(0)
    x, y = x - mx, y - my
    gram = (x.T @ x / len(x)).cpu().numpy()
    cross = (x.T @ y / len(x)).cpu().numpy()
    ridge = max(1e-12, 1e-4 * np.diag(gram).mean())
    gram.flat[::len(gram)+1] += ridge
    return gram, cross, mx.cpu().numpy(), my.cpu().numpy()


def regress(features, targets, width):
    gram, cross, mx, my = moments(features, targets)
    if width == len(gram):
        indices = list(range(width))
    else:
        g, r = gram.copy(), cross.copy()
        indices = []
        for _ in range(width):
            scores = (r*r).sum(axis=1) / np.maximum(g.diagonal(), 1e-30)
            scores[indices] = -np.inf
            idx = int(scores.argmax())
            indices.append(idx)
            direction = g[:, idx].copy() / g[idx, idx]
            r -= np.outer(direction, r[idx].copy())
            g -= np.outer(direction, g[idx].copy())
    weights = np.linalg.solve(gram[np.ix_(indices, indices)], cross[indices])
    bias = my - mx[indices] @ weights
    return indices, torch.from_numpy(weights.T), torch.from_numpy(bias)


def compress(teacher, x):
    student = build_raw_sat([0., 0.], [1., 1.], 1., 'compressed_context').cuda().eval()
    for key in ('muscle_stems', 'inception', 'embedding', 'head'):
        getattr(student, key).load_state_dict(getattr(teacher, key).state_dict())
    for key in ('emg_mean', 'emg_scale', 'target_scale', 'position'):
        getattr(student, key).copy_(getattr(teacher, key))
    local = teacher.token_pool(teacher.inception(teacher.waveform_features(x)))
    seq = teacher.embedding(local.transpose(1, 2)) + teacher.position
    original = seq
    for i, layer in enumerate(teacher.encoder):
        original = layer(original)
        block = student.encoder[i]
        if i == 0:
            attn, norm, norm_ff, first, second = (block.self_attn, block.norm1, block.norm2,
                                                  block.linear1, block.linear2)
        else:
            attn, norm, norm_ff = block.attention, block.norm, block.ff[0]
            first, second = block.ff[1], block.ff[4]
        attn.load_state_dict(layer.self_attn.state_dict())
        norm.load_state_dict(layer.norm1.state_dict())
        norm_ff.load_state_dict(layer.norm2.state_dict())
        v = norm(seq)
        q = v if i == 0 else v[:, -1:]
        residual = seq if i == 0 else seq[:, -1:]
        residual = residual + attn(q, v, v, need_weights=False)[0]
        activations = layer.activation(layer.linear1(norm_ff(residual)))
        target = original if i == 0 else original[:, -1:]
        indices, weights, bias = regress(activations, target - residual, first.out_features)
        first.weight.copy_(layer.linear1.weight[indices])
        first.bias.copy_(layer.linear1.bias[indices])
        second.weight.copy_(weights)
        second.bias.copy_(bias)
        seq = block(seq)
    return student, student.head[:-1](seq[:, -1])


@torch.inference_mode()
def main(run_id):
    spec = read_json(CONFIG.with_name('raw_sat_temporal.json'))
    base = read_json(CONFIG.with_name(spec['reference_config']))
    ref = configured_path(spec['reference_run'])
    reference = read_json(ref / 'manifest.json')
    baseline = configured_path(base['baseline_study'])
    dataset, data, configs = baseline_context(baseline)
    assert sha256(dataset) == reference['identity']['dataset_sha256']
    seeds, conditions = base['seeds'], base['conditions']
    assert seeds == list(range(5))
    run = configured_path(spec['output_root']) / run_id
    run.mkdir(parents=True, exist_ok=False)
    manifest = dict(method_version='ss_rawsat_train_only_compression_v1', status='compressing',
                    reference=str(ref), reference_sha256=sha256(ref / 'manifest.json'),
                    dataset_manifest=str(dataset), dataset_sha256=sha256(dataset), subjects=data['subjects'],
                    seeds=seeds, conditions=conditions, training_configs=configs, width=32, ridge_ratio=0.0001,
                    pairing='seed i and (i+1) modulo 5', code={p.name:sha256(p) for p in
                    (Path(__file__), CONFIG.parents[2]/'src/ultra_speed_decoding/raw_sat.py',
                     CONFIG.parents[2]/'src/ultra_speed_decoding/raw_sat_study.py')})
    write_json(run/'manifest.json', manifest)
    with TemporaryDirectory(prefix='ss_rawsat_compression_') as directory:
        cache = Path(directory)
        cache_training(cache, dataset, data)
        for person in data['subjects']:
            with np.load(cache/f'{person}.npz') as arrays:
                for condition in conditions:
                    cfg = configs[condition]
                    train = {s:{'y':arrays[f'train_{s}_y'], 'x':waveform(arrays[f'train_{s}_x'])}
                             for s in cfg['training_speeds']}
                    teachers, digests = [], []
                    for seed in seeds:
                        part = Path('fits')/person/condition/f'seed_{seed}'
                        folder = locate_archived_fit(ref, reference, part) / part
                        digest = sha256(folder/'equal.pt')
                        assert digest == read_json(folder/'result.json')['files']['equal.pt']
                        digests.append(digest)
                        net = build_raw_sat([0.,0.], [1.,1.], 1., 'single_scale').cuda().eval()
                        net.load_state_dict(torch.load(folder/'equal.pt', map_location='cpu', weights_only=True))
                        teachers.append(net)
                    for seed in seeds:
                        pools = select_pools(train, cfg, seed)
                        x = torch.as_tensor(np.concatenate([train[s]['x'][pools[s]] for s in cfg['training_speeds']]),
                                            device='cuda', dtype=torch.float32)
                        student, features = compress(teachers[seed], x)
                        folder = run/'fits'/person/condition/f'seed_{seed}'
                        folder.mkdir(parents=True)
                        torch.save({k:v.cpu() for k,v in student.state_dict().items()}, folder/'equal.pt')
                        peer = (seed+1) % len(seeds)
                        targets = (teachers[seed](x) + teachers[peer](x)) / (2 * student.target_scale)
                        _, weight, bias = regress(features, targets, features.shape[1])
                        torch.save(dict(weight=weight.float(), bias=bias.float()), folder/'distilled_head.pt')
                        write_json(folder/'result.json', dict(teacher_sha256=digests[seed], peer_sha256=digests[peer],
                                   samples={s:len(p) for s,p in pools.items()}, files={
                                   f:sha256(folder/f) for f in ('equal.pt','distilled_head.pt')}))
            print('Compressed', person, flush=True)

    def read_state(person, condition, seed):
        folder = run/'fits'/person/condition/f'seed_{seed}'
        return torch.load(folder/'equal.pt', map_location='cpu', weights_only=True)

    def distill_state(person, condition, seed):
        state = read_state(person, condition, seed)
        folder = run/'fits'/person/condition/f'seed_{seed}'
        head = torch.load(folder/'distilled_head.pt', map_location='cpu', weights_only=True)
        state.update({f'head.4.{k}':v for k,v in head.items()})
        return state

    def pair_state(person, condition, seed):
        return {f'branches.{i}.{k}':v for i,s in enumerate((seed,(seed+1)%len(seeds)))
                for k,v in read_state(person, condition, s).items()}

    for name, variant, load in (('single','compressed_context',read_state),
                                ('distilled','compressed_context',distill_state),
                                ('pair','compressed_pair',pair_state)):
        folder = run/name
        folder.mkdir()
        held_out(folder, dataset, data, conditions, seeds, ablation=variant, load_state=load)
    manifest.update(status='evaluated')
    write_json(run/'manifest.json',manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or args.run_id in ('', '..'):
        parser.error('run_id must be a directory name')
    main(args.run_id)
