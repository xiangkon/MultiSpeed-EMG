"""Validation metrics, routing interventions and cycle-level response measures."""
from itertools import permutations

import numpy as np
from scipy.signal import savgol_filter

from .data import SPEEDS
from .evaluation import BINS, error_metrics, speed_bin
from .low_speed_analysis import motion_states
from .moe import instantaneous_class


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else None


def score(actual, prediction, time, trial, bins):
    result = {}
    groups = {'overall': np.ones(len(actual), dtype=bool),
              **{s: trial == s for s in SPEEDS},
              **{name: bins == i for i, name in enumerate(BINS)},
              'slow_low': (trial == 'slow') & (bins == 1),
              **{f'{direction}_{name}': (bins == i) & (sign * actual > 0)
                 for i, name in enumerate(BINS) for direction, sign in (('positive', 1), ('negative', -1))}}
    for name, mask in groups.items():
        values = error_metrics(actual, prediction, time, trial, mask, 'near_stationary' not in name)
        result.update({f'{name}_{k}': v for k, v in values.items()
                       if k in ('rmse', 'nrmse', 'error_difference_rms', 'relative_error_difference_rms',
                                'sample_count', 'adjacent_pair_count', 'bias')})
        target = values['target_rms']
        moving = mask & (bins > 0)
        result[f'{name}_rms_ratio'] = rms(prediction[mask]) / target if target else None
        result[f'{name}_direction_error'] = float(np.mean(actual[moving] * prediction[moving] < 0)) if moving.any() else None
        result[f'{name}_zero_output'] = float(np.mean(prediction[mask] == 0)) if mask.any() else None
    result['equal_trial_rmse'] = float(np.mean([result[f'{s}_rmse'] for s in SPEEDS]))
    for speed in SPEEDS:
        at = trial == speed
        y, p, t = actual[at], prediction[at], time[at]
        y_index, p_index = np.abs(y).argmax(), np.abs(p).argmax()
        result[f'{speed}_global_peak_amplitude_difference'] = float(abs(p[p_index]) - abs(y[y_index]))
        result[f'{speed}_global_peak_time_difference_s'] = float(t[p_index] - t[y_index])
    for metric in ('nrmse', 'relative_error_difference_rms'):
        result[f'low_minus_high_{metric}'] = result[f'low_{metric}'] - result[f'high_{metric}']
    straight = np.zeros(len(actual), dtype=bool)
    for speed in SPEEDS:
        at = trial == speed
        straight[at] = motion_states(time[at], actual[at], bins[at], .2)[0]['straight_low']
    values = error_metrics(actual, prediction, time, trial, straight)
    eligible = values['sample_count'] >= 20 and values['adjacent_pair_count'] >= 10
    result.update({f'nonturn_low_{k}': v if eligible or k.endswith('count') else None for k, v in values.items()})
    return result


def matrix_rows(groups, labels, gates, name):
    rows = []
    selected = gates.argmax(axis=1)
    for label in labels:
        at = groups == label
        for expert in range(gates.shape[1]):
            rows.append(dict(grouping=name, group=str(label), expert=expert, windows=int(at.sum()),
                             weight=float(gates[at, expert].mean()) if at.any() else None,
                             argmax_fraction=float(np.mean(selected[at] == expert)) if at.any() else None,
                             entropy=float(np.mean(-np.sum(gates[at] * np.log(np.maximum(gates[at], 1e-15)),
                                                          axis=1)) / np.log(3)) if at.any() else None))
    return rows


def classification(actual, predicted, scope):
    matrix = np.zeros((3, 3), dtype=int)
    np.add.at(matrix, (actual, predicted), 1)
    support = matrix.sum(axis=1)
    diag = matrix.diagonal()
    valid = support > 0
    return dict(scope=scope, windows=int(matrix.sum()),
                balanced_accuracy=float(np.mean(diag[valid] / support[valid])) if valid.any() else None,
                macro_f1=float(np.mean(2 * diag[valid] / (support + matrix.sum(axis=0))[valid])) if valid.any() else None,
                **{f'actual_{i}_predicted_{j}': int(matrix[i, j]) for i in range(3) for j in range(3)})


def routing(actual, prediction, time, trial, bins, edges, gates, experts, train_gates,
            train_trial, train_classes, model):
    classes = instantaneous_class(actual, edges)
    trial_class = np.array([SPEEDS.index(s) for s in trial])
    selected = gates.argmax(axis=1)
    state = np.full(len(actual), 'uncertain', dtype='<U16')
    for s in SPEEDS:
        at = trial == s
        masks, pivots, uncertain = motion_states(time[at], actual[at], bins[at], .2)
        around = np.any(np.abs(time[at, None] - pivots) <= .2 + 1e-8, axis=1)
        state[at] = np.where(uncertain, 'uncertain', np.where(around, 'turn', 'away'))
    masks = {'overall': np.ones(len(trial), dtype=bool),
             **{s: trial == s for s in SPEEDS},
             **{name: bins == i for i, name in enumerate(BINS)},
             'turn': state == 'turn'}
    gate_rows = matrix_rows(np.zeros(len(actual), dtype=int), (0,), gates, 'overall')
    gate_rows += matrix_rows(trial, SPEEDS, gates, 'trial')
    gate_rows += matrix_rows(bins, range(4), gates, 'instant_four')
    gate_rows += matrix_rows(classes, range(3), gates, 'instant_gate')
    gate_rows += matrix_rows(np.sign(actual), (-1, 0, 1), gates, 'direction')
    gate_rows += matrix_rows(state, ('turn', 'away', 'uncertain'), gates, 'turn')
    if model == 'M2':
        for groups, valid_groups, evaluation, name in (
            (train_trial, SPEEDS, trial, 'trial'), (train_classes, range(3), classes, 'instant'),
        ):
            matrix = np.stack([train_gates[groups == g].mean(axis=0) for g in valid_groups])
            order = max(permutations(range(3)), key=lambda p: sum(matrix[i, j] for i, j in enumerate(p)))
            aligned = matrix_rows(evaluation, valid_groups, gates[:, order], f'{name}_train_aligned')
            for row in aligned:
                row['original_expert'] = order[row['expert']]
            gate_rows += aligned
    class_rows = []
    if model == 'M3':
        class_rows.append(classification(trial_class, selected, 'overall'))
        class_rows.extend(classification(trial_class[bins == i], selected[bins == i], name)
                          for i, name in enumerate(BINS))
    if model == 'M4':
        class_rows.append(classification(classes, selected, 'overall'))
        class_rows.extend(classification(classes[trial == s], selected[trial == s], s) for s in SPEEDS)
    average_gate = train_gates.mean(axis=0)
    outputs = {'dynamic': prediction, 'uniform': experts.mean(axis=1), 'training_mean': experts @ average_gate,
               **{f'expert_{i}': experts[:, i] for i in range(3)}}
    interventions = [dict(mode=mode, **score(actual, out, time, trial, bins))
                     for mode, out in outputs.items()]
    similarity, changes = [], []
    continuous = (trial[1:] == trial[:-1]) & np.isclose(np.diff(time), .02, atol=1e-8, rtol=0)
    dg = np.diff(gates, axis=0)
    a = np.sum(gates[1:] * np.diff(experts, axis=0), axis=1)
    b = np.sum(dg * experts[:-1], axis=1)
    np.testing.assert_allclose((a+b)[continuous], np.diff(prediction)[continuous], atol=1e-5, rtol=1e-5)
    for name, mask in masks.items():
        pairs = continuous & mask[1:] & mask[:-1]
        for i, j in ((0, 1), (0, 2), (1, 2)):
            x, y = experts[mask, i], experts[mask, j]
            correlation = float(np.corrcoef(x, y)[0, 1]) if len(x) > 1 and x.std() > 0 and y.std() > 0 else None
            similarity.append(dict(group=name, first=i, second=j, correlation=correlation, output_difference_rms=rms(x-y)))
        changes.append(dict(group=name, pairs=int(pairs.sum()), a_rms=rms(a[pairs]), b_rms=rms(b[pairs]),
                            actual_change_rms=rms(np.diff(actual)[pairs]),
                            change_error_rms=rms((a+b-np.diff(actual))[pairs]),
                            **{f'gate_{k}_change_rms': rms(dg[pairs, k]) for k in range(3)}))
    degeneracy = [dict(expert=i, average_gate=float(gates[:, i].mean()),
                       training_average_gate=float(average_gate[i]), argmax_rate=float(np.mean(selected == i)),
                       gate_sd=float(gates[:, i].std()), low_usage=bool(gates[:, i].mean() < .05 or np.mean(selected == i) < .05))
                  for i in range(3)]
    return dict(gates=gate_rows, classification=class_rows, interventions=interventions, similarity=similarity,
                gate_change=changes, expert_usage=degeneracy)


def angle_events(time, angle, scope, config):
    """Use the frozen minimum-to-minimum cycles and split-local angle maxima."""
    inside = (time >= scope['start_time']-1e-8) & (time < scope['stop_time_exclusive']-1e-8)
    time = time[inside]
    angle = savgol_filter(angle[inside], config['label_smoothing_frames'], config['label_polynomial_order'])
    half_cycles, turns = [], []
    boundaries = scope['cycle_boundaries_seconds']
    for index, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        at = np.flatnonzero((time > start + 1e-8) & (time < end - 1e-8))
        if not len(at):
            continue
        top = float(time[at[np.argmax(angle[at])]])
        half_cycles.extend([(index, start, top, 1), (index, top, end, -1)])
        turns.append((index, top, -1))
        if index > 0:
            turns.append((index, start, 1))
    return half_cycles, turns


def zero_crossings(time, values):
    active = np.flatnonzero(values != 0)
    for left, right in zip(active[:-1], active[1:]):
        if values[left] * values[right] >= 0 or not np.allclose(np.diff(time[left:right+1]), .02, atol=1e-8, rtol=0):
            continue
        direction = int(np.sign(values[right]))
        if right > left + 1:
            crossing = (time[left+1] + time[right-1]) / 2
        else:
            crossing = time[left] - values[left] * (time[right] - time[left]) / (values[right] - values[left])
        yield crossing, direction


def response(time, target, prediction, reference):
    peaks, turns = reference
    rows = []
    span = .02 + 1e-8
    for cycle, start, stop, sign in peaks:
        at = np.flatnonzero((time >= start-1e-8) & (time <= stop+1e-8))
        covered = bool(len(at) > 1 and abs(time[at[0]] - start) <= span
                       and abs(time[at[-1]] - stop) <= span
                       and np.allclose(np.diff(time[at]), .02, atol=1e-8, rtol=0))
        yi = at[np.argmax(sign * target[at])] if covered else None
        pi = at[np.argmax(sign * prediction[at])] if covered else None
        eligible = bool(covered and sign * target[yi] > 0)
        matched = bool(eligible and sign * prediction[pi] > 0)
        rows.append(dict(event='peak', cycle=cycle, direction=sign, eligible=eligible, matched=matched,
                         amplitude_difference=float(sign * (prediction[pi] - target[yi])) if matched else None,
                         time_difference_s=float(time[pi] - time[yi]) if matched else None, extra_crossings=None))
    crossings = list(zero_crossings(time, prediction))
    for cycle, pivot, direction in turns:
        at = time[(time >= pivot - .2 - 1e-8) & (time <= pivot + .2 + 1e-8)]
        eligible = bool(len(at) > 1 and at[0] <= pivot - .2 + span and at[-1] >= pivot + .2 - span
                        and np.allclose(np.diff(at), .02, atol=1e-8, rtol=0))
        local = [(t, d) for t, d in crossings if abs(t - pivot) <= .2 + 1e-8] if eligible else []
        choices = [t - pivot for t, d in local if d == direction]
        rows.append(dict(event='turn', cycle=cycle, direction=direction, eligible=eligible, matched=bool(choices),
                         amplitude_difference=None, time_difference_s=float(min(choices, key=abs)) if choices else None,
                         extra_crossings=max(0, len(local) - bool(choices)) if eligible else None))
    return rows
