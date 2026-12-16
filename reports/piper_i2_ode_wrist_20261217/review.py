"""Check the shareable I2 results. No need for original demonstrations or GPU."""
import json, hashlib, statistics
from pathlib import Path
D=Path(__file__).parent
def read(name):return json.loads((D/name).read_bytes())
qc=read('audit.json')
for n,h in qc['code'].items():
    p=D/'code'/n
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h,n
    compile(p.read_bytes(),n,'exec')
assert len(qc['code'])==24 and qc['verified'] and qc['source_files_checked']==72
assert qc['front_smoke']['passed'] and qc['p0_smoke']['passed']
assert max(qc['geometry'].values())<1.e-6
assert qc['anchors']['data']['episodes']==50
assert len(qc['anchors']['slots'])==10 and sum(qc['anchors']['slots'])==32
assert sum(qc['anchors']['data']['windows_by_phase'])==qc['anchors']['data']['eligible']
prior=read("prior.json")
assert len(prior)==64
known={row[0] for row in prior}
seen=set()
for s,n in [('train',50),('val',8),('test',8)]:
    v=qc['splits'][s]
    label=qc['labels'][s]
    assert v['episodes']==n==len(qc['owners'][s])
    assert v['frames']==label['valid']+label['masked'] and sum(label['classes'])==label['valid']
    assert v['windows']==sum(label['stages'])
    assert sum(k in known for k in qc['owners'][s])=={'train':44,'val':7,'test':7}[s]
    assert not any(k[9:15] in ['182711','184454'] for k in qc['owners'][s])
    seen.update(qc['owners'][s])
assert len(seen)==66 and not seen.intersection(qc['scope']) and len(qc['scope'])==6
runs=read('history.json')
for group,epochs in [('J',50),('JP',10),('OBS',35),('delay',3)]:
    h=runs[group]
    assert [r['epoch']for r in h]==list(range(1,epochs+1))
    for e,item in enumerate(h,1):
        assert item.get('steps',item.get('updates',321*e))==321*e
        assert all(v>=0 and v<1000 for v in item.get('losses',item.get('loss')))
    if group=='J':
        assert all(sum(r['phase_counts'])==10243 and sum(r['batch_counts'])==10243 for r in h)
        print('J slots', [sum(r['phase_counts'][i]for r in h)for i in range(5)])
assert [r['rows'] for r in runs['J'][:10]]==[r['rows'] for r in runs['JP']]
evidence=read('paired.json')
scores=read('evaluation.json')
check=read('model_audit.json')
assert check['hashes']==scores['sha256'] and check['plans_verified']
assert check['delta']['changed_field']>0 and check['delta']['frozen_gripper']>0
assert check['obs']['passed'] and check['delay']['smoke_updates']==3
assert check['wrist']['train_episodes']==50 and check['wrist']['sha']==check['hashes']['wrist.npz']
assert check['hashes']['ema_003.pt']==check['delta']['target']==runs['delay'][-1]['sha']
assert check['delta']['source']==check['delay']['label_source']
for s in ['val','test']:
    rows=scores[s]
    assert len(rows)==8 and all(len(q['phases'])==8 for q in rows)
    print(s,sum(q['anchors'] for q in rows),'anchors, mean mm',round(statistics.mean(q['mae']for q in rows),2),'end',round(statistics.mean(q['end_mm'] for q in rows),2))
    print('timing', [sum(q['events'][i][0]for q in rows)for i in range(5)])
    print('phase end mm',[round(statistics.mean(q['phases'][i]['end_mm']for q in rows if q['phases'][i]),2)for i in range(8)])
    print('phase direction', [round(statistics.mean(q['phases'][i]['direction']for q in rows if q['phases'][i] and q['phases'][i]['direction'] is not None),4)for i in range(8)])
    print('phase grip', [round(statistics.mean(q['phases'][i]['grip']for q in rows if q['phases'][i] and q['phases'][i]['grip'] is not None),4)for i in range(8)])
    c=read('coverage.json')[s]
    assert [q['rank'] for q in c]==[q['rank']for q in rows]
    print('observable reference steps',[sum(sum(q['reference_coverage'][i]) for q in c)for i in range(5)])
    pairs=evidence[s]
    assert [r['rank']for r in pairs]==[r['rank']for r in rows]
    assert len(set(r['rank']for r in rows))==8
    for r in pairs:
        hold,axis,both=r['pair_pass']
        assert 0<=both<=min(hold,axis)<=max(hold,axis)<=r['eligible']
        assert len(r['events'])==4 and all(len(e)==8 for e in r['events'])
        assert r['all_within_six']==sum(all(t is not None and abs(t)<=6 for t in row)for row in zip(*r['events']))
    print('pairs with hold, axis, both, eligible', [sum(r['pair_pass'][i]for r in pairs) for i in range(3)]+[sum(r['eligible'] for r in pairs)])
    for i in range(4):
        times=[t for r in pairs for t in r['events'][i] if t is not None]
        print('edge',i,'hits, median signed / abs frames, within 6',len(times),statistics.median(times),statistics.median(map(abs,times)),sum(abs(t)<=6 for t in times))
    print('all 4 within 6 frames', [r['all_within_six']for r in pairs],sum(r['all_within_six'] for r in pairs))
case=read('case9.json')
assert case['rank']==9 and case['gap_after_relative']==[7]
assert len(case['annotations'])==8
assert sum(row['onset'][1] for row in case['annotations'])==0
assert all(row['later'][:2]==[27,27] for row in case['annotations'])
assert set(q['rank'] for q in scores['val']).isdisjoint(q['rank']for q in scores['test'])
print('Verified code, 50/8/8 split, recorded hashes and metric summaries.')
