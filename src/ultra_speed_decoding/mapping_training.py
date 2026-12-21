"""Paired MSE optimization and prediction exports for the stage 2 controls."""
import numpy as np
import torch

from .mapping_models import build, permutations, ridge_readouts, shuffle
from .data import SPEEDS, write_json
from .mapping_protocol import keys, window
from .moe import state_hash


def trial_slices(data):
    start = 0
    for speed in SPEEDS:
        end = start + int((data['trial']==speed).sum())
        yield speed, slice(start, end)
        start = end


def validation_losses(model, x, y, valid, orders, slow_only):
    scores = {}
    with torch.no_grad():
        for speed, section in trial_slices(valid):
            if slow_only and speed != 'slow':
                continue
            batch = x[section]
            if orders is None:
                prediction = model(batch)[:,0]
                mse = (prediction-y[section]).square().mean()
            else:
                errors = [(model(shuffle(batch, order[section]))[:,0]-y[section]).square().mean()
                          for order in orders]
                mse = torch.stack(errors).mean()
            scores[speed] = float(mse)
    if not np.isfinite(list(scores.values())).all():
        raise ValueError('Nonfinite validation score')
    return scores


def infer(model, x, valid, orders=None, capture=False):
    outputs, features = [], []
    hook = None
    if capture:
        hook = model.dropout.register_forward_pre_hook(lambda _, args: features.append(args[0].cpu().numpy()))
    try:
        with torch.no_grad():
            for order in ([None] if orders is None else orders):
                chunks = []
                for _, section in trial_slices(valid):
                    batch = x[section] if order is None else shuffle(x[section], order[section])
                    chunks.extend(model(part)[:,0].cpu().numpy() for part in batch.split(256))
                outputs.append(np.concatenate(chunks))
    finally:
        if hook is not None:
            hook.remove()
    predictions = outputs[0] if orders is None else np.stack(outputs)
    if not np.isfinite(predictions).all():
        raise ValueError('Nonfinite prediction')
    return predictions, np.concatenate(features) if capture else None


def draw_plan(name, plan, n_steps):
    if name.startswith('E'):
        indices = plan['E']
    elif name == 'D0':
        indices = plan['D0']
    else:
        indices = plan['D2']
    for i, batch in enumerate(indices[:n_steps]):
        n = int(plan['slow_n'][i]) if name in ('D1','D1N','H-S') else 64
        yield batch[:n]


def check_mse(prediction, actual):
    error = abs(prediction) - abs(actual)
    product = prediction*actual
    pieces = (np.maximum(error,0)**2, np.minimum(error,0)**2, np.maximum(-4*product,0))
    np.testing.assert_allclose(sum(pieces), (prediction-actual)**2, rtol=1e-5, atol=1e-7)


def keyed_rows(data):
    return data['tick'] * 10000 + data['cycle_in_split'] * 10 + np.searchsorted(
        sorted(SPEEDS), data['trial'])


def orders_for_e1(folder, settings, subject, train, valid, indices, device):
    train_order = permutations(keyed_rows(train)[indices], settings, subject, 0, 1)[0]
    selection = permutations(keyed_rows(valid), settings, subject, 1, settings['selection_permutations'])
    evaluation = permutations(keyed_rows(valid), settings, subject, 2, settings['evaluation_permutations'])
    for bank in (train_order,selection,evaluation):
        if not np.all(np.sort(bank,axis=-1)==np.arange(settings['early_rows'])):
            raise ValueError('Invalid early-history permutation')
    np.savez_compressed(folder/'permutations.npz', selection=selection, evaluation=evaluation)
    return [torch.as_tensor(bank, dtype=torch.long, device=device) for bank in (train_order, selection, evaluation)]


def train_model(folder, name, spec, network, scaler, subject, seed, train, valid, plan, device,
                steps, features=None):
    folder.mkdir(parents=True, exist_ok=True)
    budget = spec['training']
    model = build(name, spec, network, scaler, seed)
    initial = state_hash(model.state_dict())
    model.to(device)
    # CUDA starts its dropout stream at the W200 seed. CPU initialization has a separate stream.
    if device == 'cuda':
        torch.cuda.manual_seed(seed)
    else:
        torch.manual_seed(seed+31000)
    optimizer = torch.optim.Adam(model.parameters(), lr=budget['learning_rate'])
    scale = network['target_scale_rad_s']
    inputs = features if features is not None else (train['x'],valid['x'])
    x, vx = [torch.as_tensor(v, dtype=torch.float32, device=device) for v in inputs]
    y, vy = [torch.as_tensor(d['y'], dtype=torch.float32, device=device) for d in (train,valid)]
    train_order = selection = evaluation = None
    if name=='E1':
        train_order, selection, evaluation = orders_for_e1(folder,spec['E'],subject,train,valid,plan['E'][:steps],device)
        sample = shuffle(vx, selection[0])
        torch.testing.assert_close(sample[...,15:], vx[...,15:], atol=0, rtol=0)
        torch.testing.assert_close(sample[...,:15].sort().values, vx[...,:15].sort().values, atol=0, rtol=0)
    slow_only = name in ('D0','D1','D1N','H-S')
    mixed_d = name in ('D2','H-M')
    main = 'equal' if name.startswith('E') else 'slow'
    options = ['slow','equal'] if mixed_d else [main]
    records, history, traces = {}, [], []
    total_slow = 0
    n_slow = int((train['trial']=='slow').sum())
    limit = budget['gradient_clip']
    for step, batch in enumerate(draw_plan(name,plan,steps), 1):
        model.train()
        total_slow += int((batch < n_slow).sum())
        idx = torch.as_tensor(batch, device=device)
        samples = x[idx]
        if train_order is not None:
            samples = shuffle(samples, train_order[step-1])
        optimizer.zero_grad(set_to_none=True)
        squared = ((model(samples)[:,0]-y[idx])/scale).square()
        denominator = len(batch) if name=='D1N' else 64
        loss = squared.sum()/denominator
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), limit, error_if_nonfinite=True)
        check = step % budget['validation_interval']==0 or step==steps
        if check:
            before = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
        optimizer.step()
        trace = [loss.detach()*scale**2, norm, norm*torch.clamp(limit/(norm+1e-6), max=1.)]
        if mixed_d:
            sizes = [21+int((step-1)%3==i) for i in range(3)]
            trace.extend(part.mean()*scale**2 for part in squared.detach().split(sizes))
        traces.append(torch.stack(trace))
        if not check:
            continue
        update = torch.linalg.vector_norm(torch.nn.utils.parameters_to_vector(model.parameters()).detach()-before)
        model.eval()
        scores = validation_losses(model,vx,vy,valid,selection,slow_only)
        criteria = dict(slow=scores['slow'],equal=float(np.mean(list(scores.values()))))
        history.append(dict(step=step, slow_exposures=total_slow, update_norm=float(update),
                            **{f'validation_{s}_mse':v for s,v in scores.items()},
                            **{f'criterion_{k}':criteria[k] for k in options}))
        if step % 1000 == 0:
            print(f'{subject}/{seed} {folder.parent.name}/{name} {step}/{steps} '
                  f'{main} validation MSE {criteria[main]:.5f}', flush=True)
        for rule in options + (['endpoint'] if step==steps else []):
            value = criteria[main if rule=='endpoint' else rule]
            if rule in records and records[rule]['score'] <= value:
                continue
            records[rule] = dict(selected_step=step, score=value, slow_exposures=total_slow,
                                 state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
    values = torch.stack(traces).cpu().numpy()
    labels = ['objective_rad_s_squared','gradient_before','gradient_after']
    if mixed_d:
        labels += [f'{s}_mse' for s in SPEEDS]
    sizes = plan['slow_n'][:steps] if name in ('D1','D1N','H-S') else np.full(steps,64)
    np.savez_compressed(folder/'optimization.npz', batch_size=sizes, **dict(zip(labels,values.T)))
    window.td.csv_table(folder/'selection_history.csv',history)
    for rule, saved in records.items():
        model.load_state_dict(saved['state_dict'])
        torch.save(dict(**saved, rule=rule, model=name, subject=subject, seed=seed, network=network,
                        target_unit='rad/s', initialization_sha256=initial), folder/f'{rule}.pt')
        prediction,_ = infer(model,vx,valid,evaluation)
        check_mse(prediction,valid['y'])
        np.savez_compressed(folder/f'{rule}_validation.npz', predicted_rad_s=prediction, **keys(valid))
    return dict(model=name, primary=main, parameters=sum(p.numel() for p in model.parameters()),
                initialization_sha256=initial, steps=steps, slow_exposures=total_slow,
                clip_fraction=float(np.mean(values[:,1]>limit)), selected_step=records[main]['selected_step'],
                selected_slow_exposures=records[main]['slow_exposures'], denominator='n_s' if name=='D1N' else 64)


def readouts(run, folder, encoder, spec, network, scaler, subject, seed, train, valid, plan, device, steps):
    model = build(encoder, spec, network, scaler, seed).to(device).eval().requires_grad_(False)
    source = run/'D'/subject/f'seed_{seed}'/encoder
    rows, ridge_count = [], 0
    for rule in ('slow','endpoint'):
        saved = torch.load(source/f'{rule}.pt',map_location='cpu',weights_only=True)
        model.load_state_dict(saved['state_dict'])
        fingerprint = state_hash(model.state_dict())
        directory = folder/rule
        directory.mkdir(parents=True,exist_ok=True)
        features = []
        for split, data in [('train',train),('validation',valid)]:
            x = torch.as_tensor(data['x'], dtype=torch.float32, device=device)
            prediction, z = infer(model,x,data,capture=True)
            if z.shape != (len(x),64):
                raise ValueError('Unexpected frozen representation shape')
            if split=='validation':
                with np.load(source/f'{rule}_validation.npz') as original:
                    np.testing.assert_allclose(original['predicted_rad_s'], prediction, atol=1e-5, rtol=0)
            features.append(z)
            np.savez_compressed(directory/f'{split}_Z2.npz', Z2=z, original=prediction, **keys(data))
        ridge_count += ridge_readouts(directory,train,valid,*features,spec['D']['ridge'],rule=='endpoint')
        if rule=='slow':
            for head in spec['D']['heads']:
                rows.append(train_model(folder/head,head,spec,network,scaler,subject,seed,
                                        train,valid,plan,device,steps,features))
            if rows[0]['initialization_sha256'] != rows[1]['initialization_sha256']:
                raise ValueError('Unpaired readouts')
        if fingerprint != state_hash(model.state_dict()):
            raise ValueError('Frozen model changed')
        write_json(directory/'source.json',dict(state_sha256=fingerprint,selected_step=saved['selected_step']))
    return rows, ridge_count
