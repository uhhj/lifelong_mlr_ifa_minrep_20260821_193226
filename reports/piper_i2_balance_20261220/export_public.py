"""Export reviewed code and numeric summaries. Never include per-frame arrays, weights,
fit coefficients, camera data, local paths, individual feedback states, or feature caches.
"""
from origin import *
import audit_rank,selection
from freeze import verify_sources
from sensitivity_final import analyze,paired
from math import isfinite
PUB=DEST/'released'
def send(n,obj):
    assert Path(n).name==n and n.endswith('.json')
    text=json.dumps(obj,ensure_ascii=True,allow_nan=False,separators=(',',':'),sort_keys=True,default=lambda v:v.tolist())+'\n'
    (PUB/n).write_text(text)
def only(t,keys):return {k:t[k]for k in keys.split()}
def short(v,d=6):
    if isinstance(v,list):return [short(x,d)for x in v]
    if isinstance(v,dict):return {k:short(x,d)for k,x in v.items()}
    if isinstance(v,float):return round(v,d)
    return v
def ledger(name,lock):
    trials={};calendars={}
    for fn in sorted(DEST.glob('*_plan.json')):
        a=result(fn.stem)
        info=a['train']
        n=fn.stem
        assert a['unmodified'] and set(a['plans'])==set(a['smoke'])
        calendars[n]=dict(count=len(a['plans']),batch=info['batch'],sequences=info['sequences'],
            paired=info.get('paired_steps',0),draws=info['samples'],sequence_ids=info['sequential'],input_sha=sha(fn),
            smoke_updates=2,interval=a['interval'],initial=a['initial'],steps=a['steps'],validation=a['validation'])
        for tag in a['plans']:
            v=result(tag+'_done')
            assert v['baseline']==BASE_SHA and v['jaw']==JAW_HASH and v['station_ok']
            assert lock['sources'][tag]==n
            h=result(tag+'_history')
            assert len(h)==15 and h[-1]['step']==1800
            assert min(h,key=lambda r:r['score'])['step']==v['best']['step']
            assert all(len(k)==len(a['smoke'][tag][0])and k[-1]>0 and all(map(isfinite,k))for k in a['smoke'][tag])
            trials[tag]=dict(batch=n,mode=v['config']['mode'],head=v['weight'],steps=v['steps'],best=v['best']['step'],
                    scores=[round(r['score'],7)for r in h],memory_mib=v['peak_mib'],source=sha(DEST/(tag+'_done.json')))
    assert set(lock['sources'])==set(trials)
    send('training.json',dict(families=calendars,variants=trials,pretrain=inc.PARENT,base=BASE_SHA,jaw=JAW_HASH,
         initial_validation=result('pose_fit_plan')['before']['response']['history']['six'],
         selected_validation=short(result(name+'_done')['metrics']),
         initial_empty=result('pose_fit_plan')['before']['empty']))
    return trials
def comparisons(name,lock):
    board=audit_rank.rank()
    assert [r['name']for r in board]==lock['order']
    assert all(sha(DEST/(k+'_field.json'))==x for k,x in lock['fields'].items())
    assert all(verify0['jaw'] for r in board for verify0 in result(r['name']+'_field')['trials'])
    send('scores.json',dict(choice=name,original_order=[r['name']for r in sorted(board,key=lambda r:r['score'])],
        order=lock['order'],source=sha(DEST/'audit_rank.py')))
    for i in range(0,len(board),20):
        send('candidates_%d.json'%(i//20+1),short(board[i:i+20],7))
    obj=result(name+'_sensitivity')
    pair={}
    for lab,tag in [('baseline','aligned'),('selected',name)]:
        s,a=analyze(tag)
        assert obj['data'][tag]==sha(DEST/(tag+'_private.npz'))
        assert json.loads(json.dumps(s,default=lambda v:v.tolist()))==obj[lab]
        if lab=='baseline':old=a
        else:assert paired(old,a)==obj['changes']
        m=obj[lab]
        pair[lab]=dict(metrics=m['metrics'],worst=m['worst'],ms=m['ms'])
        field=result(tag+'_field')
        pair[lab]['closing']=field['fixed']['closing']
        pair[lab]['approach']=field['approach']
        pair[lab]['onset']=field['trials'][3]['onset']
        pair[lab]['controls']={k:{x:field['dynamic'][k][x]for x in ['rest','fitted']}for k in ['hold','empty','m7']}
        for r,f in zip(m['runs'],field['trials']):
            r.update(orientation_deg=f['angular_held'],events_total=len(f['changes']))
        send(lab+'_trials.json',short(m['runs']))
    send('response.json',short(pair))
    send('paired_changes.json',obj['changes'])
    return len(board)
def movement(name):
    causes=result(name+'_causes')
    assert causes['station_ok']
    for v in causes['runs']:
        x=v['feedback']
        # Leave only magnitudes, joint-5 difference, and the endpoint diagnosis.
        for t in ['sent_joint_change','feedback_joint_change']:
            data=x.pop(t);x[t+'_max_degree']=max(map(abs,data));x[t+'_j5_degree']=data[4]
    send('reference_checks.json',short(causes))
    table={}
    for key in ['aligned','neutral',name]:
        r=result(key+'_coast')
        assert r['station_ok']
        table[key]=dict(stats=r['stats'],total={})
        for k,v in r['history'].items():
            table[key]['total'][k]=dict(valid=v['valid'],end=v['path']['points']['50'],command=v['sent']['points']['50'])
    send('slip.json',short(table))
def prepare():
    begin(False)
    pub_lock=result('locked')
    name=pub_lock['choice']
    assert pub_lock['sources']==verify_sources()
    assert pub_lock['audit']==sha(DEST/'audit_rank.py') and pub_lock['scorecard']==sha(DEST/'selection.py')
    PUB.mkdir(exist_ok=True)
    stats=result('indices');replay=result('reproduction')
    assert stats['console_files']==197 and stats['intact'] and replay['matched'] and replay['intact']
    send('index.json',dict(data=stats,checks=replay['checks'],features=only(result('statistics'),'source n dims source_hash file intact'),
          closure_training=result('easing')['train'],disturbed={t:only(r,'n late source unique_groups view_sha') for t,r in result('disturbed')['splits'].items()}))
    training=ledger(name,pub_lock)
    count=comparisons(name,pub_lock)
    movement(name)
    pack=result(name+'_bundle')
    held=result(name+'_held')
    final=result(name+'_verification')
    assert all(d['station_ok']for d in [pack,held,final,pub_lock])
    assert pack['jaw']==final['jaw']==JAW_HASH
    assert pack['head']==held['head']==pub_lock['head']==training[name]['head']
    assert pack['weight']==sha(DEST/(name+'_offline.pt'))==final['weight']
    assert held['locked']==sha(DEST/'locked.json') and held['index']==stats['split']['test']['sha']
    assert final['source']==sha(DEST/'bundle.py') and held['code']==sha(DEST/'holdout.py')
    assert all(r['rows']==s['n'] and r['inputs']==s['inputs']for r,s in zip(final['records'],stats['archive']))
    send('demonstrations.json',held)
    assert verify()
    stress=result(name+'_stress')
    width=result(name+'_width')
    assert stress['locked']==held['locked'] and stress['station_ok'] and width['station_ok']
    send('refits.json',stress)
    send('width_diagnostic.json',width)
    payload=dict(evidence={p.name:sha(p)for p in sorted(PUB.glob('*.json'))if p.name!='provenance.json'},
        adapter=pack,verification=final,locked=only(pub_lock,'choice head step mode jaw base selection observed at'),
        inputs=pub_lock['fields'],previous_sources=sha(FROZEN_DIR/'public_summary/provenance.json'),
        immutable=sha(DEST/'station_before_private.json'),checked_files=len(result('station_before_private')),intact=True,
        code={p.name:sha(p)for p in sorted(DEST.glob('*.py'))},at=clock())
    send('provenance.json',payload)
    print('PASS PUBLIC SUMMARY',name,count,len(payload['code']),len(list(PUB.glob('*.json'))))
if __name__=='__main__':prepare()
