"""Recalculate the jaw-only comparisons from the adjacent summary."""
import json,statistics
from pathlib import Path
e=json.loads(Path(__file__).with_name('evidence.json').read_text(encoding='utf-8'))
runs=e['runs']
assert [v['n']for v in runs]==[343,689,147,683]
assert sum(v['replans']for v in runs)==237
assert [v['recorded']['changed']for v in runs]==[0,108,0,119]
assert sum(len(v['recorded']['events']) for v in runs)==8
extra=statistics.median(t-u for t,u,_ in e['handle_to50'])
assert abs(extra-e['extra'])<1e-5
for i,v in enumerate(runs):
    for key in ('recorded','current'):
        a=v[key]
        for j,stage,score,goal in a['events']:
            assert (stage in (3,4))==(goal==30)
            assert (j,goal) in [(b[0],b[1])for b in a['writes']]
        if i in (0,2):
            assert not a['changed'] and 'split' not in a
            continue
        start,end,close,opened,duration=a['times']
        assert a['changed']==end-start
        assert abs(opened-close-duration)<2e-5
        for target,variant in [('5','original'),('30','split')]:
            d=duration*(a['rad']-e['angles'][target])/(e['angles']['55']-a['rad'])
            for x,y in zip([d,opened+d,opened+d+extra,23-opened-d-extra],a[variant]):
                assert abs(x-y)<.00004
        assert a['split'][2]<a['full']<23 and a['slower']<23
        assert all(b[2]<e['r90']for b in a['locations'])
        print(i+1,key,a['split'])
print('Checked frozen observations and modeled delays only.')
