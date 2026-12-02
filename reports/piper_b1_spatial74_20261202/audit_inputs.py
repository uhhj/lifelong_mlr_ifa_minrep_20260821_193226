"""Check the public admission receipt from episode identities, outcome metadata and source hashes."""
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def doc(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def main():
    manifest = doc(ROOT/'manifest.json')
    cov = doc(ROOT/'coverage.json')
    identity = doc(ROOT/'source_identity.json')
    selected = ROOT.parent/'piper_b1_retakes_20261202/direction_24.json'
    assert digest(selected) == manifest['additional_selection_sha256']
    assert digest(ROOT/'manifest.json') == cov['manifest_sha256'] == identity['combined_manifest']
    episodes = manifest['episodes']
    ids = [e['id'] for e in episodes]
    assert len(ids) == len(set(ids)) == 74 and len(cov['episodes'])==74
    assert episodes[0]['start']==0 and all(a['stop']==b['start'] for a,b in zip(episodes,episodes[1:]))
    assert episodes[49]['stop']==cov['original_rows']==9731
    assert episodes[-1]['stop']==cov['rows']==16126 and cov['new_rows']==6395
    selected_by_group = doc(selected)['assignments']
    assert set(ids[50:])=={e['id'] for group in selected_by_group.values() for e in group}
    grid = cov['audited_windows']
    for group, expected in {'right':(20,20),'left':(21,20),'far':(19,17),'near':(27,24)}.items():
        entries = selected_by_group[group]
        assert len(entries)==6
        assert all(grid[e['id']]['sampled']==len(e['windows']) for e in entries)
        assert tuple(sum(grid[e['id']][key] for e in entries) for key in ('sampled','horizontal')) == expected
    assert sum(len(v) for v in cov['masked_gripper'].values())==4
    assert sum(cov['episodes'][e]['wood']>0 for e in ids[50:])==14
    assert sum(cov['episodes'][e]['jaws'] for e in ids[50:])==0
    assert cov['evaluation_disjoint_count']==52
    prior=doc(ROOT.parent/'piper_b1_spatial_ode_20261201/episode_outcomes.json')
    replay={r['episode'] for r in prior['windows']} | {e for r in prior['swaps'] for e in r['pair']}
    assert replay.isdisjoint(ids)
    preflight = doc(ROOT/'preflight.json')
    assert preflight['batch_size']==32 and preflight['fk_max_abs_error_mm']<.001
    assert all(math.isfinite(g) and g>0 for g in preflight['action_loss_gradients'].values())
    assert all(math.isfinite(v) for v in preflight['smoke_losses'].values())
    print('PASS 74 independent training episodes, 16126 frames, 87/81 windows, 4 single-channel masks')


if __name__ == '__main__':
    main()
