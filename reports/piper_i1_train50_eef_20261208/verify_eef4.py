"""Recheck selection, episodes, matched training and logged outputs using metadata only."""
import json,statistics as s,math,hashlib
from pathlib import Path
d=json.loads(Path(__file__).with_name('evidence.json').read_bytes())
p=d['preflight'];r=d['results'];smoke=d['smoke']
assert p['verified'] and max(p['check'].values())<1e-7
assert [p['splits'][g]['episodes'] for g in ('train','val','test')]==[50,8,8]
assert len(set(t['rows'] for t in smoke.values()))==1
assert all(min(t['vision'])>0 and t['graph_max_diff']==0 for t in smoke.values())
assert smoke['D']['previous_max_change']==smoke['D']['feedback_max_change']==0
h=hashlib.sha256(json.dumps(p['epoch_rows']).encode()).hexdigest()
def check(x,y):assert math.isclose(x,y,abs_tol=1e-5),(x,y)
names=None
for g in 'ABCD':
    a=r[g];status=a['status']
    assert a['row_hash']==h and a['steps']==list(range(321,16051,321))
    assert status['stage']=='complete' and len(status['sha'])==10 and status['steps']==16050
    assert [x[-1] for x in a['scores']]==list(range(5,51,5))
    assert min(a['scores'])[-1]==a['chosen']==a['acceptance']['selected']['epoch']
    assert a['acceptance']['epoch50']['epoch']==50
    for tag,k in a['acceptance'].items():
        assert k['group']==g and k['split']=='test'
        assert status['sha']['ema_%03d.pt'%k['epoch']]==k['weight']
        b=k['summary'];v=k['outcomes'];w=k['wrist_swap']
        assert len(v)==8 and b['approach_episodes']==8 and b['fallback_40']==0
        ids=[x['episode'] for x in v]
        if names is None:names=ids
        assert names==ids and len(set(ids))==8
        for n in ('windows','approach_windows','timing_covered','frames'):
            assert sum(x[n] for x in v)==b[n]
        assert b['windows']==1343 and b['approach_windows']==515
        for n in ('approach_mm','endpoint_mm','rotation_deg','endpoint_p95_mm'):
            check(s.median(x[n] for x in v),b[n])
        for mode in ('1','3'):
            for phase in ('close','release'):
                events=[x['events'][mode]['phases'][phase] for x in v]
                tt=[x for x in events if x['status']=='timed']
                stats=b['binary50'][mode][phase]
                assert len(tt)==stats['timed'] and stats['within_8_frames']==sum(abs(x['offset_frames'])<=8 for x in tt)
                assert abs(s.median(x['offset_ms'] for x in tt)-stats['signed_median_ms'])<=.00051
        for n in ('scored','pairs','toward_gt1','away_gt1','within_1'):
            assert w[n]==sum(x[n] for x in w['by_row'])
        assert w['scored']==192==w['toward_gt1']+w['away_gt1']+w['within_1']
        print(g,tag,k['epoch'],b['approach_mm'],b['endpoint_mm'],w['toward_gt1'],w['away_gt1'])
    field=d['all_queries'][g]
    assert [x['windows'] for x in field]==[53,65]
    for x in field:
        assert x['intents']==0 and x['min_width_mm']>=50 and x['min_width_at_solves']>=50
        assert x['toward']+x['away']<=x['early_left_subset']
for tag in ('selected','epoch50'):
    z=lambda g:[x['approach_mm'] for x in r[g]['acceptance'][tag]['outcomes']]
    print('D beats C',tag,sum(b<a for a,b in zip(z('C'),z('D'))),'of 8')
print('Verified.')
