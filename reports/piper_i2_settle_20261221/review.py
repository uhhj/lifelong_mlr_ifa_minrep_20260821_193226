"""Verify aggregate outcomes, percentages and frozen identities without model or image access."""
from pathlib import Path
import hashlib,json,math
D=Path(__file__).resolve().parent
def read(name):return json.loads((D/(name+'.json')).read_bytes())
def main():
    e=read('evidence');tr=read('outcomes');s=read('horizon')
    assert e['station']==201 and e['shared']==76 and len(tr)==len(s['trials'])==5
    assert e['settings']==dict(close=5,cube=30,open=55,duration=30,transport='pika_usb17')
    assert [k['count']for k in tr]==[455,210,320,269,704]
    assert sum(r['baseline_checked']for r in tr)==1254
    assert all(x['maximum_projection_error']<1.e-9 for x in tr[:-1])
    assert sum(i['identical_jaw']for i in e['reload'])==1958
    assert max(i['max_mm'] for i in e['reload'])<.00001
    for p in (e['hashes'],e['chain']):
        for h in p.values():assert len(h)==64 and int(h,16)>0
    assert e['hashes']['steady_offline.pt'].startswith('cbc2749b82e3')
    assert e['hashes']['sustain_offline.pt'].startswith('5952c7579e2c')
    assert e['hashes']['retain_step.pt'].startswith('f8fc20450a42')
    sp=e['split_audit']
    assert sum(z['episodes']for z in sp.values())==66
    assert [sp[k]['valid']for k in ['train','val','test']]==[20711,3316,3317]
    assert [sp[k]['anchored']for k in ['train','val','test']]==[49,8,7]
    assert sum(e['sampled'])==2430*256
    assert min(('local','joint','paired'),key=lambda k:e['tuning'][k]['score'])=='paired'
    assert all(sp[k]['final']['approach_equal']and not sp[k]['final']['changes'] for k in sp)
    assert e['first_test']['changes']==2 and e['first_test']['unchanged']==7
    assert [v['first_close']for v in tr]==[145,139,121,124,127]
    assert sum(v['pre_identical']for v in tr)==656
    for i,(a,b)in enumerate(zip(tr,s['trials'])):
        assert a['first_close']==a['before'][0][0]==a['after'][0][0]==a['pre_identical']
        assert all(v[0]==0 for v in a['existing_projection'].values())
        if i==4:
            assert a['before']==a['after'] and all(v[1]==[381]for v in a['existing_projection'].values())
            assert [r[0]for r in a['actual_events']]==[126,210,360,474,527]
            assert [r[0]for r in a['after']]==[127,212,365,478,530]
            assert [a['stable'][k]['out']for k in ('immediate','contact')]==[53,53]
            assert [a['loaded'][k]['out']for k in ('immediate','contact')]==[66,61]
        else:
            assert all(not v[1]for v in a['existing_projection'].values())
            assert a['closing']['contact'][1]>a['closing']['immediate'][1]
            assert a['gap']['original_open']==0 and a['gap']['n']==a['gap']['new_open']
            assert a['gap']['outward2']==0
            assert all(z['mm']==5 for z in a['opening_replay'])
            assert all(z['open']==z['cube']==0 for z in a['held_replay'])
            for method in b.values():
                assert method['close']['mean'][2][1]>method['close']['mean'][0][1]
        for method in b.values():
            assert all(q['counts']==[q['total']]*3 for q in method.values()if isinstance(q,dict))
    assert sum(z['gap']['new_open']for z in tr[:4])==649
    assert sum(z['probe_ablation'][0]for z in tr[:4])==5
    assert sum(z['probe_ablation'][1]for z in tr[:4])==3
    def counts(period,side):return [sum(u['lateral'][period][side][i]for u in tr[:4]) for i in range(3)]
    assert counts('before','plus')==[36,10,10] and counts('before','minus')==[32,31,31]
    assert counts('during','plus')==[41,14,33] and counts('during','minus')[0]==0
    assert [z['gap']['open_window']for z in tr[:4]]==[166,152,144,138]
    third=tr[2]
    assert third['gripper'][1]==[5.]*8 and third['after']==[[121,5],[144,55]]
    head=third['loaded'];assert round(head['contact']['extreme'][1],2)==1.82
    assert abs(third['at140_100ms']['contact'][1])<1.
    bank=e['synthetic']['held']
    assert sum(g['clean']for g in bank.values())==sum(g['n']for g in bank.values())==450
    assert sum(g['n']for k,g in bank.items()if k.startswith('test'))==210
    s0=e['synthetic_sides']['test']
    assert [s0[k]['closer']for k in ('X+','X-','Y-')]==[61,61,124]
    assert s0['wrist_centroid']['positive']==61
    assert all(math.isfinite(z) for z in (i['max_mm']for i in e['reload']))
    assert round(100*(1-head['contact']['extreme'][1]/head['immediate']['extreme'][1]))==71
    assert [round(head[k]['ab'][0],2)for k in ('immediate','blend','contact')]==[.53,.66,.05]
    assert [round(abs(t),2)for t in third['following']][::2]==[7.02,.35]
    assert all(x['new_open']==x['n'] and x['max_abs'][1] < 1 for x in [t['gap']for t in tr[:4]])
    assert all(len(t['opening_replay'])==len(t['held_replay'])==3 for t in tr[:4])
    for z in tr[:4]:
        assert all(53.40<=t['obs_at_retry']<=54.50 for t in z['opening_replay'])
        assert all(t['n']==22 for t in z['held_replay'])
    assert [round(t['closing']['contact'][1],2) for t in tr]==[2.60,3.87,2.25,2.90,-.35]
    assert [t['index_under16'] for t in tr]==[161,149,135,135,138]
    assert [t['paired']['close']['total']for t in s['trials']]==[11,5,9,6,6]
    assert [round(t['paired']['close']['mean'][2][1],2) for t in s['trials']]==[4.72,7.90,4.36,6.51,.62]
    assert s['trials'][4]['paired']['settled']['out'][::2]==[52,51]
    assert [v[1]for v in tr[4]['after']]==[5,55,30,55,5]
    assert [round(tr[4]['stable'][k]['ab'][1],2)for k in ('immediate','contact')]==[6.28,6.03]
    assert sp['train']['anchored_natural']==[293,563,16190] and sum(sp['train']['per_type'][1:])==15610
    assert [sp[t]['final']['unchanged']for t in ('train','val','test')]==[50,8,8]
    assert all(sum(t['clean']for t in e['synthetic'][k].values())==449 for k in ('settle','separate'))
    assert all(e['tuning'][k]['best']==v for k,v in (('paired',1944),('revisit',594),('ease',972),('sense2',1458),('held',27)))
    assert sp['test']['phase']['sustain']['over1mm']==5
    print('PASS 50/8/8 | 1958 paired windows | 656 before close | 649 loss windows')
    print('PASS lateral 14/41 -> 33/41 | established M7 53/57 | 450 generated sequences')
    print('PASS 12 reopening curves and 12 held-gap probes | cumulative M7 caveat retained')
if __name__=='__main__':main()
