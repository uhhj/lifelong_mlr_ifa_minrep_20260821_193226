"""Independently tally paired D25 endpoints, directions and camera transitions."""
from collections import Counter
import json
import statistics
from pathlib import Path


def read(root,name):
    return json.loads((root/name).read_bytes())


def bucket(value):
    if value is None:return 'unscored'
    if value>1:return 'toward'
    if value< -1:return 'away'
    return 'within1'


def verify(root):
    records=read(root,'pairs.json')
    summary=read(root,'summary.json')
    episodes={r['rank'] for r in read(root,'episodes.json')}
    ids={(r['receiver'],r['donor'],r['frame']) for r in records}
    assert len(ids)==len(records) and all((b,a,t) in ids for a,b,t in ids)
    assert episodes=={r['receiver'] for r in records} and len(episodes)==8
    for row in records:
        diff=row['offset_change_px']
        side=None if diff is None or abs(diff)<5 else ('left' if diff<0 else 'right')
        assert row['expected']==side
        for mode,x in row['changes'].items():
            expected=None if side is None else x['wrist_left_mm']*(1 if side=='left' else -1)
            assert x['toward_mm']==expected
            assert abs(x['wrist_left_mm'])<=x['displacement_3d_mm']+1e-7
        assert row['changes']['unchanged']['displacement_3d_mm']==0
    for label,subset,ref in [('all',records,summary['modes'])]+[
        (s,[r for r in records if r['expected']==s],summary['by_expected'][s]) for s in ('left','right')]:
        for mode in ref:
            values=[r['changes'][mode]['toward_mm'] for r in subset if r['expected']]
            counts=Counter(bucket(v) for v in values)
            assert len(values)==ref[mode]['scored']
            assert all(counts[k]==ref[mode][k] for k in ('toward','away','within1'))
            assert abs(statistics.median(values)-ref[mode]['median_toward_mm'])<1e-6
    scored=[r for r in records if r['expected']]
    change=Counter((bucket(r['changes']['wrist']['toward_mm']),bucket(r['changes']['both']['toward_mm'])) for r in scored)
    print(json.dumps({'pairs':len(ids),'scored':len(scored),'wrist_to_both_counts':{k:{v:change[k,v] for v in ('toward','away','within1')} for k in ('toward','away','within1')}}))


if __name__=='__main__':verify(Path(__file__).resolve().parent)
