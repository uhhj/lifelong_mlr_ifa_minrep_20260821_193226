"""Audit alignment with the previous 74-demo evaluation and regenerate score tables."""
import json
from pathlib import Path
from score import summarize


def read(path):
    return json.loads(path.read_bytes())


def audit(root):
    prev=root.parent/'piper_b1_spatial74_20261202'
    a=read(root/'outcomes.json')
    b=read(prev/'episode_outcomes.json')
    fit=read(root/'fit.json')
    assert a['identity']['parent_sha256']==b['identity']['candidate_sha256']==fit['parent_sha256']
    assert set(fit['train_ids'])=={r['id'] for r in read(prev/'manifest.json')['episodes']}
    assert set(fit['train_ids']).isdisjoint(a['replay_ids']) and len(set(a['replay_ids']))==52
    assert fit['validation_episodes']==0 and fit['source_frames']==16126
    assert fit['usable_windows']==14424 and fit['optimizer_updates']==50*113
    assert fit['head_sha256']==a['identity']['head_sha256']
    assert len(a['windows'])==len(b['windows'])==212 and len(a['swaps'])==len(b['swaps'])==64
    def keyw(r):
        return (r['episode'],r['frame'],r['phase'],r['group'],r['direction'])
    def keys(r):
        return (tuple(r['pair']),r['recipient'],r['donor'],r['view'])
    prior={keyw(r):r for r in b['windows']}
    now={keyw(r):r for r in a['windows']}
    assert set(now)==set(prior) and len(now)==212
    diff=[]
    for k,r in now.items():
        assert r['expert']==prior[k]['expert']
        diff.extend(abs(i-j) for i,j in zip(r['current'],prior[k]['spatial']))
    prior={keys(r):r for r in b['swaps']};now={keys(r):r for r in a['swaps']}
    assert set(now)==set(prior) and len(now)==64
    diff.extend(abs(r['current']-prior[k]['spatial']) for k,r in now.items())
    assert max(diff)==a['original_max_abs_replay_error_mm'] and max(diff)<.02
    assert summarize(a)==read(root/'scores.json')
    assert sum(a['solver_counts']['natural'].values())==8*len(a['windows'])
    assert sum(a['solver_counts']['swap_input'].values())==8*len(a['swaps'])
    assert a['solver']['max_eight_step_z_drift_mm']['max']<.101
    assert a['solver']['max_eight_step_orientation_drift_deg']['max']<.101
    assert len(fit['loss'])==50
    print('PASS existing reference replay, training identities, checkpoint lineage, all four directions and all groups')


if __name__=='__main__':
    audit(Path(__file__).resolve().parent)
