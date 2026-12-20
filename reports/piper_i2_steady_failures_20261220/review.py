"""Recompute headline comparisons using only the reviewed aggregate evidence."""
from pathlib import Path
import json
import math
from statistics import mean

def load(name):
    return json.loads(Path(__file__).with_name(name+'.json').read_bytes())

def approx(x,y,tol=.005):
    assert math.isclose(x,y,abs_tol=tol),(x,y)

def main():
    if not __debug__:
        raise RuntimeError("Run this audit without -O")
    geo,mid,bus=map(load,['geometry','pulling','bus'])
    pair,app,swap,anchor=map(load,['paired','approach','swap','anchored'])
    dire,jaw,meta=map(load,['directions','jaw','sources'])
    t=geo['trial']
    s,o,m=t[:5],t[5:7],t[7]
    assert len(t)==8 and len(pair)==5 and len(app)==7
    assert geo['source_sha']==meta['hashes'] and meta['counts']==[5,5]
    assert len(set(geo['input_sha']))==8
    assert meta['software']['i1_eef_ik.py']==geo['fk']
    assert meta['software']['runner.py']==bus['runner']
    assert meta['software']['bus.py']==bus['mapping']
    assert dict(meta['catalog_keys'])['sha256']=='cbc2749b82e3cb675c1e9d18e8bcbfc398f279899a337d19e4ef0c52c421b2f4'
    assert all(e['n']==e['history_complete'] and e['missing_states']==0 for e in t)
    assert sum(e['n'] for e in s)==1128
    assert [e['n'] for e in s]==[e['n']for e in pair]==[e['n'] for e in bus['records']]
    assert all(e['phases_equal'] and e['maximum_error']==0 and e['head_error']==0 for e in pair)
    assert all(e['reproduction_error']==0 for e in app)
    assert [e['close']['j']for e in t[:7]]==[e['n'] for e in app]
    assert sum(e['n']for e in app)==810
    print('PASS    5 field runs, 1128 execution observations, 810 paired approach observations across 7 runs')
    for a,n,k,jplus,jnum,mx,ma,rise in [(o,234,37,51,56,18.385,16.09,80.16),(s,576,0,1,137,6.256,2.842,2.31)]:
        assert sum(e['close']['j']for e in a)==n
        assert sum(e['predicted_lift5']for e in a)==k
        assert sum(e['early_j6_plus']for e in a)==jplus
        assert sum(e['early_n']for e in a)==jnum
        approx(mean(abs(e['pose']['160']['delta'][0]) for e in a),mx)
        approx(mean(e['pose']['160']['angle']for e in a),ma)
        approx(max(e['max_rise']for e in a),rise)
        print('PASS    Y=160 mm, mean |dx| %.3f mm, orientation %.3f deg, peak rise %.2f mm, up>5 %d/%d'%(mx,ma,rise,k,n))
    for a,model,side,want in [(app[:5],'steady','neg',[54,55]),(app[:5],'steady','pos',[0,23]),
                              (app[:5],'E15','neg',[55,55]),(app[:5],'E15','pos',[0,23]),
                              (app[5:],'E15','pos',[6,91]),(app[5:],'steady','pos',[91,91])]:
        assert [sum(e[model][side][k]for e in a) for k in ('improves','n')]==want
    assert sum(e['steady']['up_5']for e in app)==0
    assert sum(e['E15']['up_5']for e in app[5:])==37
    assert sum(e['E15']['up_5']for e in app[:5])==0
    for i,d in enumerate(dire['records'][:7]):
        for side,key in [('neg','lower_x'),('pos','higher_x')]:
            source=app[i]['steady' if i<5 else 'E15'][side]
            assert [source['improves'],source['n']]==d[key]
    assert dire['demo_proxy_n']==46
    assert [round(e['first_50']['travel'][0],1)for e in dire['records'][:5]]==[13.1,-2.8,20.0,-1.7,40.4]
    assert all(e['grip']['relative_m7'][0]>10 for e in s)
    print('PASS    Directional asymmetry verified on both sets of inputs')
    assert mid['train']['n']==46 and mid['train']['below_minus25']==0
    approx(mid['train']['range_xyz'][2][2],-5.086)
    approx(mid['train']['range_xyz'][0][2],-21.73)
    for d,u in zip(mid['records'],jaw['records']):
        i=d['id']
        e=t[i]['grip']
        assert i==u['id']
        assert e['at']['j']==d['first_contact']
        assert e['held_motion']['delta']==d['held_end']
        if d['m'] is not None:
            r=d['m']
            approx(sum(r['z_parts']),r['travel'][2],.01)
            approx(e['middle']['delta'][2],r['travel'][2],.01)
        if i<5:
            assert u['has_motor_trace']==u['wrist_approach']==False
    assert [e['closing_toggle_count']for e in jaw['records']]==[2,0,6,0,4,0]
    arr=mid['records'][:2]
    assert [e['m']['travel'][2]for e in arr]==[-31.62,-32.766]
    assert [e['m']['abs_motor']for e in arr]==[1043,1045]
    assert sum(e['m']['n']for e in arr)==50
    assert all(e['m']['sent_lower']==e['m']['intended_lower']==e['m']['n'] for e in arr)
    assert max(e['m']['max_gap']for e in arr)==.53
    assert mid['records'][-1]['m']['travel'][2]==3.03
    for model,want in [('E15',-4.942),('steady',-5.757),('sent',-5.732)]:
        rows=[d['parts']['middle'][model]for d in pair[:2]]
        assert all(d['down2']==d['n']==d['out']for d in rows)
        approx(sum(d['n']*d['dx_y_z'][2]for d in rows)/50,want,.001)
    print('PASS    Mid-pull: 50/50 lower raw targets, 50/50 lower dispatched targets. Actual dz -31.620, -32.766 vs M7 +3.030')
    for collection in [swap,anchor]:
        for x in collection:
            assert x['n']==x['stop']-x['first']
            part='middle' if x['index']<2 else 'held'
            assert x['masks']['actual']['mean']==pair[x['index']]['parts'][part]['steady']['dx_y_z']
    for name,want in [('actual',-5.757),('jaw',-5.754),('axes',-2.639),('J6',-2.426),('wrist',-6.109)]:
        approx(sum(d['n']*d['masks'][name]['mean'][2]for d in anchor[:2])/50,want,.001)
    assert arr[0]['after']['to50']is None and arr[0]['after']['wmax']==37.61
    assert jaw['records'][0]['release']['to50']is None
    assert jaw['records'][1]['spikes'][0]['width_at_send']==[55.0123,0,55.0123]
    approx(mid['records'][5]['after']['to50'],.946)
    assert bus['records'][0]['first_error_ms']==-.4103
    assert [e['ack']for e in bus['records']]==[False,True,True,True,True]
    assert [e['reason']for e in bus['records']]==['can','manual','jaw_bounds','manual','jaw_bounds']
    for i,dj in [(2,-2.710),(4,-3.518)]:
        a=bus['records'][i]
        (_,p),(_,q)=a['joint5_first_last']
        approx(q-p,dj,.001)
        assert abs(a['last_requested_j5'][1]-a['last_requested_j5'][0])<.012
    print('PASS    Matched-state replay, jaw and archived bus summaries. No physical force or damage time inferred.')

if __name__=='__main__':
    main()
