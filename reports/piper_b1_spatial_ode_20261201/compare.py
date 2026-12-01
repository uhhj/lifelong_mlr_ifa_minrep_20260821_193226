"""Offline A/B on the 16 archived placement pairs and 20 cross-session demonstrations."""

import json
from pathlib import Path
import sys

import numpy as np

from prepare import MANIFEST, digest, read, write


DIRECTIONS = ('left', 'right', 'near', 'far')
MODELS = ('expert', 'original', 'spatial')


def median(values):
    return round(float(np.median(values)), 6) if len(values) else None


def summarize(document):
    def windows(items, phase):
        summary = {}
        for version in MODELS:
            vals = np.asarray([r[version] for r in items]).reshape(-1, 3)
            p, a, z = vals.T
            if phase == 'correct':
                summary[version] = dict(projection_mm=median(p), advance_mm=median(a),
                                        reverse=int(np.count_nonzero(p < 0)), farther=int(np.count_nonzero(a < 0)))
            else:
                summary[version] = dict(z_mm=median(z), up=int(np.count_nonzero(z > 0)),
                                        level_or_up=int(np.count_nonzero(z >= 0)))
        return dict(windows=len(items), episodes=len({r['episode'] for r in items}), versions=summary)

    natural = {}
    for group in ('regression', 'archive', 'all'):
        rows = [row for row in document['windows'] if group == 'all' or row['group'] == group]
        correct = [r for r in rows if r['phase'] == 'correct']
        descent = [r for r in rows if r['phase'] == 'descend']
        natural[group] = dict(correction=windows(correct, 'correct'), descent=windows(descent, 'descend'),
                              by_direction={d: windows([r for r in correct if r['direction'] == d], 'correct')
                                            for d in DIRECTIONS})
    pairs = {}
    for view in ('overhead', 'both'):
        rows = [r for r in document['swaps'] if r['view'] == view]
        ids = sorted({tuple(r['pair']) for r in rows})
        assert len(rows) == 32 and len(ids) == 16
        one_view = {}
        for key in ('original', 'spatial', 'spatial_fixed_geometry', 'wood_shift_mm', 'relative_shift_mm'):
            values = [np.mean([r[key] for r in rows if tuple(r['pair']) == pair]) for pair in ids]
            one_view[key] = dict(median_mm=median(values), over_1_mm=int(sum(v > 1 for v in values)),
                                 under_minus_1_mm=int(sum(v < -1 for v in values)))
        for direction in DIRECTIONS:
            by_direction = [r for r in rows if r['direction'] == direction]
            one_view[direction] = dict(swaps=len(by_direction),
                                       original_mm=median([r['original'] for r in by_direction]),
                                       spatial_mm=median([r['spatial'] for r in by_direction]))
        pairs[view] = one_view
    a = natural['archive']
    enough_swaps = pairs['overhead']['spatial']['over_1_mm'] >= 12
    fewer_reversals = a['correction']['versions']['spatial']['reverse'] < a['correction']['versions']['original']['reverse']
    fewer_up = a['descent']['versions']['spatial']['level_or_up'] < a['descent']['versions']['original']['level_or_up']
    wrist = document['wrist_gap']
    coverage = dict(windows=len(wrist), episodes=len({r['episode'] for r in wrist}),
                    median_absolute_error_mm=median([r['absolute_error_mm'] for r in wrist]))
    return dict(identity=document['identity'], episode_counts=document['episode_counts'], practice_check=document['checks'],
                natural=natural, swaps=pairs, wrist_height_check=coverage,
                acceptance=dict(overhead_pair_gate=enough_swaps, cross_session_fewer_reversals=fewer_reversals,
                                cross_session_fewer_level_or_up=fewer_up, all_pass=enough_swaps and fewer_reversals and fewer_up))


def main(out):
    import cv2
    import torch

    work, parity, direction_audit = Path(sys.argv[1]), Path(sys.argv[7]), Path(sys.argv[8])
    sys.path.insert(0, str(parity))
    import inputs as archive
    from b1_alignment_gate import wrist_block
    from spatial_policy import build_spatial_policy, tcp_mm

    def axis_of(displacement):
        right, near = axes @ displacement[:2]
        if abs(right) >= abs(near):
            return 'right' if right > 0 else 'left'
        return 'near' if near > 0 else 'far'

    def metrics(start, goal, delta, expert):
        projection = delta[:2] @ expert[:2] / max(np.linalg.norm(expert[:2]), 1e-12)
        reduction = np.linalg.norm(start[:2] - goal) - np.linalg.norm(start[:2] + delta[:2] - goal)
        return [float(projection), float(reduction), float(delta[2])]

    def original_plan(observation, anchor):
        return original.predict_action(observation, a0=anchor, eps=torch.zeros_like(anchor))['action']

    def read_spatial(observation, anchor, reference_geometry=None):
        output = []
        hook = spatial.geometry_condition.register_forward_hook(lambda _, __, value: output.append(value))
        try:
            condition, feedback, features = spatial.encode_spatial(observation)
        finally:
            hook.remove()
        normalize = spatial.normalizer['action']
        start = normalize.normalize(anchor)
        plan = spatial.integrate(start, feedback, condition, spatial.n_action_steps)
        fixed = None
        if reference_geometry is not None:
            frozen_condition = condition - output[0] + reference_geometry
            fixed = normalize.unnormalize(spatial.integrate(start, feedback, frozen_condition, spatial.n_action_steps))
        return normalize.unnormalize(plan), output[0], features, fixed

    def endpoint(plan):
        array = plan[0].detach().float().cpu().numpy()
        assert array.shape == (8, 7) and np.isfinite(array).all()
        return archive.xyz(station, array[-1])

    def measured_gap_check(ep, frame, rec, point, target, features):
        # Same criterion as training, applied after selecting the fixed replay windows.
        gap = point[2] - target[2]
        if not -5 <= gap <= 60 or np.linalg.norm(point[:2] - target[:2]) > 65:
            return
        tracked = sum(wrist_block(cv2.imread(str(paths[ep][j]))) is not None for j in range(frame - 1, frame + 2)
                      if 0 <= j < rec['close'])
        if tracked >= 2 and wrist_block(cv2.imread(str(paths[ep][frame]))) is not None:
            wrist_gap.append(dict(episode=ep, frame=frame, absolute_error_mm=abs(float(features['gap'][-1]) * 30. - gap)))

    original, station, stats = archive.init()
    cp = out / 'run/epoch_50.pt'
    old = archive.root / 'run/epoch_50.pt'
    candidate = torch.load(cp, map_location='cpu', weights_only=True)
    reference = torch.load(old, map_location='cpu', weights_only=True)
    assert candidate['manifest_sha256'] == reference['manifest_sha256'] == MANIFEST
    assert candidate['epoch'] == reference['epoch'] == 50
    assert candidate['global_step'] == reference['global_step'] == 15250
    assert candidate['stats'] == reference['stats'] == stats
    required = {'spatial_variant', 'flange_tip_mm', 'spatial_supervision_sha256'}
    assert {k: v for k, v in candidate['config'].items() if k not in required} == reference['config']
    assert candidate['config']['spatial_supervision_sha256'] == read(out / 'coverage.json')['supervision_sha256']
    spatial = build_spatial_policy(stats, candidate['config'])
    spatial.load_state_dict(candidate['ema'], strict=True)
    spatial = spatial.cuda().eval()
    del candidate, reference
    geometry = read(work / 'offline_diagnostics/b1_vision_contrasts_20261124/final.json')['geometry']
    pairs = geometry['pairs']
    table_map = np.asarray(geometry['table_map'])
    axes = np.asarray(read(direction_audit / 'coverage.json')['axes_base_xy'])
    selected_training = set(read(out / 'coverage.json')['episodes'])
    history, paths = {}, {}
    series, wrist_gap, observations, checks = [], [], {}, {}
    parity_mm = 0.
    for group in ('regression', 'archive'):
        fixed_windows = read(archive.last / f'windows_{group}.json')
        audited_outputs = read(parity / f'paired_{group}.json')
        assert set(fixed_windows) == set(audited_outputs) and not selected_training.intersection(fixed_windows)
        observations[group] = len(fixed_windows)
        for ep, rec in archive.subjects(group):
            c = rec['close']
            picked = [r for r in fixed_windows[ep]['windows'] if r['grid'] and r['phase'] in ('correct', 'descend')]
            previous = {r['t']: np.asarray(r['variants']['train_zero']['end'])
                        for r in audited_outputs[ep]['windows'] if r['grid']}
            upto = max([c - 18, *[r['t'] for r in picked]]) + 9
            frames, original_rows, _, _ = archive.episode_arrays(rec, upto)
            native = [json.loads(line) for line in (rec['folder'] / 'alignment.jsonl').read_bytes().splitlines()]
            first = next(i for i, row in enumerate(native) if row['sample_monotonic_ns'] == original_rows[0]['sample_monotonic_ns'])
            paths[ep] = archive.files(rec['folder'], 'wrist')[first:first + upto]
            _, _, _, _, tip, _, contact, goal = archive.recorded(rec, station)
            for row in picked:
                t = row['t']
                step = frames.batch(torch.tensor([t], device='cuda'))
                obs, anchor = step['obs'], step['action'][:, 7]
                actual = tip[t + 8] - tip[t]
                assert np.max(abs(actual - np.asarray(row['expert']))) < 1e-4
                v_new, _, features, _ = read_spatial(obs, anchor)
                v_old = original_plan(obs, anchor)
                if not checks:
                    by_api = spatial.predict_action(obs, a0=anchor, eps=torch.zeros_like(anchor))['action']
                    checks['candidate_prediction_api_max_abs_command_error'] = float((by_api - v_new).abs().max())
                    checks['candidate_fk_agreement_mm'] = float(np.linalg.norm(
                        tcp_mm(v_new[0, -1], spatial.flange_tip).cpu().numpy() - endpoint(v_new)))
                    assert checks['candidate_prediction_api_max_abs_command_error'] < 1e-6
                    assert checks['candidate_fk_agreement_mm'] < .001
                old_delta = endpoint(v_old) - tip[t]
                parity_mm = max(parity_mm, float(np.linalg.norm(old_delta - previous[t])))
                series.append(dict(episode=ep, group=group, frame=t, phase=row['phase'],
                                   direction=axis_of(actual) if row['phase'] == 'correct' else None,
                                   expert=metrics(tip[t], goal, actual, actual), original=metrics(tip[t], goal, old_delta, actual),
                                   spatial=metrics(tip[t], goal, endpoint(v_new) - tip[t], actual)))
                measured_gap_check(ep, t, rec, tip[t], tip[contact], features)
            if group == 'regression':
                sample = frames.batch(torch.tensor([c - 18], device='cuda'))
                history[ep] = sample, rec['visual_goal']
            del frames, paths[ep]
            print('REPLAY', group, ep, len(series), flush=True)
    observations['all'] = sum(observations.values())
    assert observations == dict(regression=32, archive=20, all=52)
    assert sum(r['phase'] == 'correct' for r in series) == 183
    assert sum(r['phase'] == 'descend' for r in series) == 29
    assert parity_mm < .02, parity_mm
    checks['original_frozen_replay_parity_max_mm'] = parity_mm

    swaps = []
    for left, right in pairs:
        for recipient, donor in ((left, right), (right, left)):
            source, goal = history[recipient]
            swap, other = history[donor]
            unit = (other - goal) / np.linalg.norm(other - goal)
            anchor = source['action'][:, 7]
            origin_old = endpoint(original_plan(source['obs'], anchor))[:2]
            base_plan, geom, original_features, _ = read_spatial(source['obs'], anchor)
            origin = endpoint(base_plan)[:2]
            for view in ('overhead', 'both'):
                obs = dict(source['obs'], overhead=swap['obs']['overhead'])
                if view == 'both':
                    obs['wrist'] = swap['obs']['wrist']
                plan, _, features, fixed = read_spatial(obs, anchor, geom)
                pixel_delta = (features['points'][-1] - original_features['points'][-1]).cpu().numpy()
                delta_base = 5. * pixel_delta @ table_map[:2]
                swaps.append(dict(pair=[left, right], recipient=recipient, donor=donor, view=view, direction=axis_of(unit),
                                  original=float((endpoint(original_plan(obs, anchor))[:2] - origin_old) @ unit),
                                  spatial=float((endpoint(plan)[:2] - origin) @ unit),
                                  spatial_fixed_geometry=float((endpoint(fixed)[:2] - origin) @ unit),
                                  wood_shift_mm=float(delta_base[0] @ unit),
                                  relative_shift_mm=float((delta_base[0] - delta_base[1]) @ unit)))
    identity = dict(original_sha256=digest(old), candidate_sha256=digest(cp), manifest_sha256=MANIFEST,
                    complete_epochs=50, optimizer_updates=15250)
    result = dict(windows=series, swaps=swaps, wrist_gap=wrist_gap, identity=identity,
                  episode_counts=observations, checks=checks)
    write(out / 'episode_outcomes.json', result)
    write(out / 'metrics.json', summarize(result))
    print('REPLAY_COMPLETE', len(series), len(swaps), flush=True)


if __name__ == '__main__':
    folder = Path(__file__).resolve().parent
    if sys.argv[1:] == ['recompute']:
        assert summarize(read(folder / 'episode_outcomes.json')) == read(folder / 'metrics.json')
        print('PASS archived outcome recomputation')
    else:
        import torch

        with torch.inference_mode():
            main(folder)
