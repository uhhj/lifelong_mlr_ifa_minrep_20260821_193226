"""Recompute the comparison from lightweight per-episode summaries."""
import json
from pathlib import Path
base=Path(__file__).parent
def read(k):return json.loads((base/(k+'.json')).read_bytes())
audit=read('check')
assert audit['station_unchanged'] and sum(audit['n'])==3913 and audit['stages_exact']==1200
for mode in ('base','full','combo','edge'):
    v=read(mode)
    assert [z['total']for z in v]==audit['n'] and sum(z['pre']for z in v)==990
    assert sum(z['contact'] for z in v[:2])==0
    if mode in ('combo','edge'):
        assert [z['first_index'] for z in v]==[z['first_index']for z in read('base')]
    if mode in ('base','full'):
        prior=json.loads((base.parent/'piper_i2_e15_jaw_20261217'/(mode+'.json')).read_bytes())
        assert [(x['early'],x['switch'])for x in prior]==[(x['early'],x['switch'])for x in v]
    print(mode, 'approach',sum(z['early']for z in v),sum(z['switch']for z in v))
    for k,total in [('handle',334),('cube',480)]:
        a=[z[k]for z in v[3:]]
        assert sum(y['hold']for y in a)==total
        for y in a:
            assert y['held_target']+y['wrong_target']+y['early']==y['hold']
            assert y['clean']==(not y['early'] and y['fixed']['signal']>0)
            assert y['stable']==(y['clean'] and not y['fixed']['reclose'])
        print(k,'early, clean, stable, reclose, immediate, first close reversed',
          sum(y['early']for y in a),sum(y['clean']for y in a),sum(y['stable']for y in a),
          sum(y['real']['reclose']for y in a),sum(y['real']['immediate']for y in a),
          sum(y['next_frame_opens']for y in a))
        if mode=='combo':
            assert all(y['real']['immediate'] and y['fixed']['immediate']for y in a)
            assert sum(y['clean'] for y in a)==3
        if mode=='edge' and k=='cube':assert sum(y['held_target']==0 for y in a)==4
