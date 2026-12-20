"""Recompute the lightweight audit on a standard library only system."""
import json,hashlib,math
from pathlib import Path
D=Path(__file__).resolve().parent
def read(name):return json.loads((D/(name+'.json')).read_bytes())
def digest(name):return hashlib.sha256((D/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
s=read('sources')
run=read('selection')
t=read('test')
data=read('families')
allruns=read('trials')
g=read('geometry')
di=read('diagnostics')
assert not s['installed'] and s['original_unchanged'] and s['code_frozen'] and s['station_changes']==s['hardware_commands']==0
for f,fingerprint in s['artifacts'].items():
    assert f.endswith('.py') and Path(f).name==f
    assert digest(f)==fingerprint,f
    compile((D/f).read_bytes(),f,'exec')
l=s['ledger']
assert l['unchanged'] and l['step']==1440 and l['a23_epoch']==13 and l['controls']==[5,30,55]
assert l['transport']=='pika_usb17' and l['duration']==30
assert [l['split'][k]['episodes'] for k in ['train','val','test']]==[50,8,8]
assert [l['split'][k]['windows'] for k in ['train','val','test']]==[21150,3408,3321]
for z in s['dispatch_check']:assert z['max_abs_rad']<1e-8
assert sum(z['checked']for z in s['dispatch_check'])==1640
seen=set()
for sp in ['train','val']:
    records=s['bank']['details'][sp]+s['event_rows'][sp]+[
        a for a in s['low_load']['sources']if a['role']==('train'if sp=='train'else 'probe')]
    hashes={a['log']for a in records}
    assert hashes.isdisjoint(seen)
    seen.update(hashes)
    assert all(0<=a['boundaries'][2]-a['boundaries'][1]<=10 for a in s['event_rows'][sp])
assert not seen.intersection(a['log']for a in s['episodes'])
assert len(set(x['log'] for x in s['episodes']))==6
print('PASS source fingerprints',len(s['artifacts']),'station files',l['station_files'])
key=run['preferred']
allmodels=steps=0
assert run['validation_source']==digest('response_fit.py')
for mode,scores in run['common_score'].items():
    assert min(scores,key=scores.get)==key and set(scores)==set(data)
for p in run['plans']:
    for name,v in p['candidates'].items():
        scores=v['scores']
        assert len(scores)*run['interval']==p['updates']
        assert abs(min(scores)-v['best'])<1e-5
        assert scores.index(min(scores))+1==v['min_step']//run['interval']
        assert all(math.isfinite(x)for row in v['smoke']for x in row)
        steps+=p['updates'];allmodels+=1
    winner=min(p['candidates'],key=lambda x:p['candidates'][x]['best'])
    assert winner==p['winner'] and p['candidates'][winner]['min_step']==p['step']
    assert all(x.startswith(('policy_head.share.','policy_head.mean_layer.'))for x in p['changed'])
    if p['family']==key:
        artifact=run['artifact']
        assert artifact['weight']==p['weight'] and artifact['name']==winner and artifact['step']==p['step']
        assert artifact['parent']==l['baseline'] and artifact['jaw']==l['a23']
    h=t['winners'][p['family']]
    assert h['archived_windows']==1832 and h['jaw_changes']==0 and h['exact_logits'] and h['exact_features']
    assert sum(h['arm'][k]['n']for k in ('approach','handle','after'))==h['arm']['all']['n']==3321
assert len(t['final_by_episode']['steady'])==len(t['final_by_episode']['candidate'])==8
print('PASS',allmodels,'fits',steps,'training updates. Locked model',artifact['name'],artifact['step'])
n=[a['n']for a in allruns]
assert n==[261,214,172,278,203,704]
for i,row in enumerate(allruns):
    assert row['tag']==s['episodes'][i]['tag'] and row['n']==s['episodes'][i]['n']
    for label in ('changes','goal'):
        assert row['steady'][label]==row['candidate'][label]
    if i<5:assert row['steady']['max_joint_error']==0
    assert all(row[k]['overlap']>=row['marks'][2]for k in ['steady','candidate'])
book={'closing':(range(5),'closing'),'hold':(range(5),'gripped'),'middle':([0,1],'middle'),
      'sides':([2,4],'gripped'),'opening':([0],'opening50'),'empty':([3],'slip'),
      'late_open':([3],'opening50'),'reference':([5],'gripped')}
for a,b in [('steady','steady'),('candidate',key)]:
    obj=data[b]
    for name,(indices,seg) in book.items():
        for mode in ['raw','matched','carried']:
            rows=[allruns[i][a]['segments'][seg][mode]for i in indices]
            v=obj['groups'][name][mode]
            assert v[:7]==[sum(x[k]for x in rows)for k in range(7)],(name,mode)
            assert all(0<=k<=v[0]for k in v[1:7])and v[6]<=v[5]<=v[4]
            for stat in [7,8]:
                for j in range(3):
                    recon=sum(x[stat][j]*x[0]for x in rows)/v[0]
                    assert abs(recon-v[stat][j])<.00016,(j,mode,recon,v[stat][j])
            if name in g['tool'][a]:
                assert g['tool'][a][name][mode]['0']==v
    for side in ['positive','negative']:
        assert obj['approach'][side]==[sum(x[a]['near'][side][i]for x in allruns[:5])for i in (0,1)]
    assert obj['approach']['pre_forward']==sum(x[a]['near']['pre_forward']for x in allruns[:5])
    assert obj['m7']['approach']['moving']==125 and obj['m7']['handle']['out'][1]==66
    assert 0<=obj['m7']['approach']['ok']<=125 and 0<=obj['m7']['handle']['out'][0]<=66
    assert g['orientation'][a]['hold']['diagnostic']['2']==[obj['groups']['hold']['raw'][j]for j in (1,2,5)]
    for error in g['orientation'][a]['overlap_failure']:
        assert allruns[error['trial']-1][a]['overlap']==error['index']
p=di['pika']
assert p['source']==s['actuation']['runner.py'] and not p['installed'] and p['no_live_access']
assert p['post_stop_only'] and p['gripper_calls']==['motor_history']
assert p['frames']==sum(n[:5]) and p['archived_rows']==999 and p['preview_skipped'] and len(p['generator_tests'])==3
assert all(all(x.values())for x in p['generator_tests'])
assert sum(di['neighbors']['slip_all']['closest'])==50
assert sum(di['neighbors']['opening50_all']['closest'])==18
assert di['width'][key]['five']['n']==240
print('PASS',sum(n),'paired windows,',sum(n[:5]),'prior commands, 0 gripper changes')
for mode in ('raw','matched','carried'):
    print('hold',mode,*[data[k]['groups']['hold'][mode][:7]for k in ('steady',key)])
print('PASS independent count and mean checks, diagnostics not installed')

assert allmodels==40 and steps==80160
for k,v in di['branches'].items():
    assert v['max_error']==0 and [r['index']for r in v['targets']]==[161,162,173]
r=read('response')
u=read('transfer')
frames=read('history')
assert key==r['name']==frames['selected']
assert r['train']==15 and r['val']==5
assert r['fit']==u['fit'][0]['kernel']==u['fit'][1]['kernel']
assert abs(u['first_curve']-u['retry_curve'])<1e-4
assert all(z['n']==250 and z['errors']==0 and z['peak_error_mm']<.002 for z in u['verified'].values())
assert set(u['scoring'])==set(data)
for side,table in frames['results'].items():
    for i,ep in enumerate(table['episodes']):
        for name,z in ep.items():
            assert z['n']==allruns[i][side]['segments'][name]['raw'][0]
            assert all(abs(m-x-y)<.00016 for m,x,y in zip(z['from_prior'],z['feedback'],z['residual']))
    for group,rows in table['stats'].items():
        paths,part=book[group]
        for method,v in rows.items():
            width={'three':3,'six':6}.get(method,1)
            assert v[0]==sum(table['episodes'][i][part]['n']-width+1 for i in paths)
            assert 0<=v[5]<=v[4]<=v[0]
for step in [3,6]:
    checks=r['checks'][str(step)]
    assert checks['val']['send']['n']==(265 if step==3 else 250)
    for fn in ('anchored','paired'):
        tab=r['simulation'][fn+'_'+str(step)]
        for group,bb in tab.items():
            assert bb['errors']==[0,0]
            for label in ('steady','candidate'):
                for line in bb[label]:
                    assert line[0]==bb['total']
                    assert 0<=line[5]<=line[4]<=line[0] and all(0<=a<=line[0]for a in line[1:4])
            assert frames['results']['steady']['stats'][group]['diff'][0]>=bb['total']
        assert tab['hold']['total']==checks['five']['send']['n']
        assert tab['reference']['total']==checks['m7']['send']['n']
    assert r['simulation']['paired_'+str(step)]['hold']['steady'][0][6]==checks['five']['send']['observed_mean']
print('PASS command increments, isolated response calibration, three/six-call replay and branch reconstruction')
q=di['separable']
assert len(q['training'])==15 and len(q['validation'])==5 and sum(q['validation'])==275
for name in ['mm12','mm55']:
    v=q[name]
    assert v['n']==sum(q['validation'])
    for row in v['linear'].values():
        assert row['total']==2*v['n'] and abs(row['correct']/row['total']-row['rate'])<.00006
        assert abs(sum(i*j for i,j in zip(row['per_log'],q['validation']))/v['n']-row['rate'])<.00011
assert run['plans'][-1]['draws']==run['plans'][-2]['draws']
print('PASS width sensitivity on held-out contexts and matched final sampling')

maxdiff=di['sensitivity_max']
assert maxdiff['trial']==5 and maxdiff['n']==49
assert maxdiff['shift']==di['width'][key]['five']['largest']
assert abs(math.dist(*maxdiff['differences'][1:])-maxdiff['shift'])<.0002
assert len(s['artifacts'])==65
assert allruns[4]['candidate']['near']['positive']==[16,21]
assert data[key]['approach']['pre_forward']==data['steady']['approach']['pre_forward']==576
assert data[key]['m7']['approach']['ok']==125 and data[key]['m7']['handle']['out']==[66,66]
assert di['width'][key]['3_slip']['out2']=={'real':42,'low':42,'held':42}
print('PASS aperture probe and principal conclusions')
