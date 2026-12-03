"""Offline replay of the previously fixed 16 placements, using the two EMA policies."""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as src:
        h = hashlib.sha256()
        for part in iter(lambda: src.read(1 << 20), b''):
            h.update(part)
        return h.hexdigest()


def save(path, result):
    temp = path.with_suffix('.partial')
    temp.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def inputs(work, dest):
    diag = work/'offline_diagnostics'
    base = diag/'b1_spatial74_20261202'
    parity = diag/'b1-parity.V7GV2joz'
    sys.argv = [sys.argv[0], *map(str,(work,work/'.b1-gate-replay.crRTKyEw',diag/'b1-relative.fVn6b0Td',
                    diag/'b1-edge.Gpc4Li5x',diag/'b1-fused.A2UiSgaj',diag/'b1-layers.ym4wCvqi',parity))]
    sys.path.insert(0,str(parity))
    import inputs as archive
    pairs = read(diag/'b1_vision_contrasts_20261124/final.json')['geometry']['pairs']
    selected = {ep for pair in pairs for ep in pair}
    assert len(pairs)==16 and len(selected)==32
    train = set(read(base/'coverage.json')['episodes'])
    assert len(train)==74 and not train & selected
    cases = {}
    for episode, rec in archive.subjects('regression'):
        if episode not in selected:
            continue
        t = rec['close']-18
        f, _, good, _ = archive.episode_arrays(rec,t+1)
        assert t>=7 and all(good[t-7:t+1])
        row = f.batch(torch.tensor([t], device='cuda'))
        cases[episode] = dict(obs={k:v.cpu() for k,v in row['obs'].items()},
                              previous=row['action'][:,7].cpu(), goal=torch.from_numpy(rec['visual_goal']))
    assert set(cases)==selected
    torch.save(dict(cases=cases,pairs=pairs), dest/'private_placement_inputs.pt')
    print('Frozen placement windows reconstructed;',len(cases),'distinct episodes;',len(train&selected),'overlap')


def policy(folder, name):
    sys.path.insert(0,str(folder/'code'))
    spec = importlib.util.spec_from_file_location(name,folder/'spatial74_policy.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cp = folder/'run/epoch_50.pt'
    checkpoint = torch.load(cp,map_location='cpu',weights_only=True)
    assert checkpoint['epoch']==50 and checkpoint['global_step']==25200
    model = module.build_spatial_policy(checkpoint['stats'],checkpoint['config'])
    model.load_state_dict(checkpoint['ema'],strict=True)
    return model.eval().cuda(), module.tcp_mm, sha(cp)


def summarize(rows):
    result={}
    for view in ('overhead','both'):
        view_rows=[r for r in rows if r['view']==view]
        groups=defaultdict(list)
        for r in view_rows:
            groups[tuple(r['pair'])].append(r)
        assert len(groups)==16 and all(len(r)==2 for r in groups.values())
        summary={}
        for model in ('baseline','candidate'):
            vals=np.asarray([np.mean([s[model] for s in group]) for group in groups.values()])
            summary[model] = dict(median_mm=float(np.median(vals)), over_1_mm=int(sum(vals>1)),
                                  under_minus_1_mm=int(sum(vals < -1)),negative=int(sum(vals<0)),
                                  by_direction={})
            for direction in ('left','right','near','far'):
                ticks=[r[model] for r in view_rows if r['direction']==direction]
                summary[model]['by_direction'][direction]=dict(n=len(ticks),
                         median_mm=float(np.median(ticks)) if ticks else None,
                         reverse_over_1_mm=sum(v < -1 for v in ticks))
        result[view]=summary
    return result


def replay(work,dest):
    base=work/'offline_diagnostics/b1_spatial74_20261202'
    data=torch.load(dest/'private_placement_inputs.pt',map_location='cpu',weights_only=True)
    cases,pairs=data['cases'],data['pairs']
    prior=read(base/'episode_outcomes.json')
    fixed={(r['recipient'],r['donor'],r['view']):r for r in prior['swaps']}
    baseline, fk, baseline_sha=policy(base,'archived_b1_base')
    candidate, _, candidate_sha=policy(dest,'archived_b1_candidate')
    assert baseline_sha==prior['identity']['candidate_sha256']
    rows=[]
    parity=0.
    invariance=0.
    for left,right in pairs:
        for key,other in [(left,right),(right,left)]:
            item, donor=cases[key],cases[other]
            obs={k:v.cuda() for k,v in item['obs'].items()}
            previous=item['previous'].cuda()
            zero=torch.zeros_like(previous)
            unit=donor['goal'].numpy()-item['goal'].numpy()
            unit=unit/np.linalg.norm(unit)

            def end(model, observed):
                actions=model.predict_action(observed,a0=previous,eps=zero)['action']
                return fk(actions[:,-1],model.flange_tip)[0,:2].cpu().numpy().astype(np.float64)

            starts=[end(m,obs) for m in (baseline,candidate)]
            modified={**obs,'agent_pos':obs['agent_pos'].clone()}
            modified['agent_pos'][:,:-1] += 1
            expected=candidate.predict_action(obs,a0=previous,eps=zero)['action']
            probed=candidate.predict_action(modified,a0=previous+1,eps=zero)['action']
            invariance=max(invariance,float((probed-expected).abs().max()))
            for view in ('overhead','both'):
                swap={**obs,'overhead':donor['obs']['overhead'].cuda()}
                if view=='both':
                    swap['wrist']=donor['obs']['wrist'].cuda()
                deltas=[float((end(m,swap)-start)@unit) for m,start in zip((baseline,candidate),starts)]
                old=fixed[key,other,view]
                parity=max(parity,abs(deltas[0]-old['spatial']))
                rows.append(dict(pair=[left,right],recipient=key,donor=other,view=view,
                                 direction=old['direction'],baseline=deltas[0],candidate=deltas[1]))
    assert parity<.02 and invariance==0., (parity,invariance)
    result=dict(metrics=summarize(rows),source_window='expert close index minus 18',
                train_episodes=74, independent_episodes=len(cases), pairs=len(pairs),
                optimization_steps=25200, training_overlap=0, baseline_sha256=baseline_sha,
                candidate_sha256=candidate_sha, max_old_replay_discrepancy_mm=parity,
                max_candidate_history_anchor_change=invariance,
                threshold_pairs_over_1_mm=12, deployed=False)
    save(dest/'outcomes.json',rows)
    save(dest/'results.json',result)
    print('Frozen 16-pair replay completed',result['metrics'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage', choices=['inputs','evaluate','verify'])
    parser.add_argument('work', type=Path)
    args=parser.parse_args()
    folder=Path(__file__).resolve().parent
    torch.set_num_threads(2)
    if args.stage=='inputs':
        inputs(args.work,folder)
    elif args.stage=='evaluate':
        with torch.inference_mode():
            replay(args.work,folder)
    else:
        assert summarize(read(folder/'outcomes.json'))==read(folder/'results.json')['metrics']
        print('Aggregate recomputation passed')
