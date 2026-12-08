"""Recompute published summaries without private recordings, checkpoints or devices."""
import ast
import json
from pathlib import Path

base = Path(__file__).resolve().parent
for p in base.glob('*.py'):
    ast.parse(p.read_bytes())
d = json.loads((base / 'evidence.json').read_bytes())
profiles = json.loads((base / 'i1_entries.json').read_bytes())
deploy = d['deployment']
assert deploy['identical_replay'] and deploy['desktop_confirmed_idle']
assert deploy['all_existing_profiles_preserved'] and not deploy['workers']
assert deploy['ui']['mode'] == 'idle' and deploy['ui']['selected'] in profiles
assert profiles[deploy['ui']['selected']]['group'] == 'D'
assert set(deploy['ui']['entries']) == set('ABCD')
assert deploy['mock']['simulated_usb_order_mm'] == [70, 30, 70]
assert deploy['mock']['preview_usb_writes'] == 0
assert set(profiles) == set(d['reports'])
for key, m in d['reports'].items():
    assert profiles[key]['sha256'] == m['sha256']
    assert m['epoch'] == {'A': 15, 'D': 35}[m['group']]
    assert len(m['windows']) == 8
    for w in m['windows']:
        assert w['rollout_steps'] == 40 and w['history_frames'] == 8
        assert max(w['max_pos_mm'], w['max_rot_deg'], w['max_width_mm']) < 1e-9
    print(key, 'simulated steps', [f['acked_sim'] for f in m['field']])
    if m['group'] != 'D':
        continue
    for i, f in enumerate(m['field']):
        assert f['query_count'] == f['n'] == (53, 65)[i]
        assert f['acked_sim'] == (30, 65)[i]
        assert min(f['min_scheduled_width_mm'], f['min_resolved_width_mm']) > 50
        e = f['estimates']
        assert len(set(x['i'] for x in e)) == len(e) == (32, 50)[i]
        assert sum(x['supported'] for x in e) == (0, 44)[i]
        hits = [x for x in e if x['excess_mm'] > 0]
        assert len(hits) == (0, 4)[i]
        assert sum(x['recompute'] for x in hits) == i
        assert max(x['ruler_excess_mm'] for x in e) < 0
        peak = max([x['excess_mm'] for x in hits], default=0)
        assert round(peak, 2) == (0, 1.26)[i]
        print(i+1, 'estimated excess', len(hits), '/', len(e), 'max mm', peak)
        assert sum((x['step_excess_mm'] or 0) > 0 for x in e) == 2*i
h = d['holdout']
assert h['windows'] * 8 == h['slots'] == 10744
assert not h['outside_nominal_joint_limits'] and max(h['ik_residuals']) < 1e-9
assert sum(x['n'] for x in h['per']) == h['count'] == 381
assert sum(x['cross'] for x in h['per']) == h['past_reference'] == 18
assert max(x['max_mm'] for x in h['per']) == h['max_excess_mm']
assert round(d['quality']['test_supported']['p90_abs_mm'], 2) == 14.57
print('holdout', h['past_reference'], '/', h['count'], 'max mm', h['max_excess_mm'])
