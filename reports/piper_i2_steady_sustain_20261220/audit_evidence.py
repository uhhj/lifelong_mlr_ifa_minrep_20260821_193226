"""Compute lightweight summaries, with independent checks against the private replay arrays."""
from staged_replay import *
from recursive import merge,view,starts
from archive_features import lines
from datetime import datetime,timezone
def stats(e):
    return {k:e[k]for k in ('n','out','straight','down','side','up','push','mean','min_z','max_z')}
def dynamic(e):
    return dict(**stats(e['measured']),closed=e['closed6'],out_closed=e['out_closed'],any=e['any_close'],down_path=e['down_path'])
def demo_check():
    result=read(D/'final_demo.json')
    r=read(D/'heldout.json')
    rows={}
    for sp in ['val','test']:
        new=result['data'][sp]
        old=r[sp]['A23'];f=r[sp]['selected']
        marks=list(new['probes'])
        ix=read(D/(sp+'_offset.json'))['by']
        counts=lambda src:[src[k]['close']for k in marks if k in src]
        z=dict(groups=marks,n=[v['n']for v in new['probes'].values()],
            A23=counts(old['probes'])+[v['a23']for v in ix.values()],
            focus=counts(f['probes'])+[v['focus']for v in ix.values()],
            retain=counts(new['probes']))
        rows[sp]=dict(A23=old['counts'],focus=f['counts'],retain=new['val'],stress=z)
    parts=read(D/'index.json')['data']
    parts['test']=r['test']['desc']
    jobs=[]
    for k,plan,result in [('initial','plan','selected'),('paired','refit_plan','refit_pick'),('distilled','anchor_plan','anchor_pick')]:
        meta=read(D/(plan+'.json'))
        assert all(sha(D/a)==h for a,h in meta['code'].items())
        assert read(D/(result+'.json'))['plan']==sha(D/(plan+'.json'))
        for tag in meta['tags']:
            data=read(D/(tag+'_done.json'))
            hist=read(D/(tag+'_history.json'))
            best=data['best']
            assert len(hist)==30 and min(hist,key=lambda a:a['cost'])==best
            assert data['updates']==2430 and data['sha']==sha(D/(tag+'_best.pt'))
            assert np.isfinite([z['loss']for z in hist]).all()
            jobs.append(dict(group=k,name=tag,epoch=best['epoch'],steps=best['steps'],cost=best['cost'],
                all8=sum(a['val']['full']==8 for a in hist),chosen_full=best['val']['full'],hash=data['sha'],
                first_loss=hist[0]['loss'][0],last_loss=hist[-1]['loss'][0],updates=data['updates'],
                peak_mib=data['peak_mib'],batch=data['config']['batch'],seed=data['config']['seed']))
    for n in ['smoke','smoke_offsets','anchor_smoke']:
        assert read(D/(n+'.json'))['smoke']['steps']==4
    return dict(splits=parts,runs=jobs,demos=rows,step_count=sum(j['updates']for j in jobs),
        synth_count=[read(D/('train_'+k+'.json'))['n']for k in ['probe','offset']],
        source_index=sha(INC/'windows.npz'),split_hash=read(J/'preflight.json')['split_hash'])
def fixed_check():
    f=read(D/'final_fixed.json');e=read(D/'fixed.json')
    assert f['raw']==sha(D/'final_fixed_private.pt')
    data=load(D/'final_fixed_private.pt')
    rec=[]
    total=0;near=[]
    for i,r in enumerate(f['replay']):
        b=archive(i);n=len(b['q'])
        assert n==r['n']
        stamp,h,v,n0=read(D/'lock.json')['records'][i]
        p,=(WD/'policy_runs').glob(stamp+'_*I2-*.jsonl')
        assert sha(p)==h and sha(p.with_suffix('')/'inputs.jsonl')==v and n0==n
        a=read(D/'case_notes.json')[i]
        for tag in ['old','new']:
            w=arr(data[f'{i}_{tag}_w'])
            assert mark(b,w)['changes']==r[tag]['changes']
        for name in ARMS:
            tag='new'if name=='refined'else 'old'
            w=arr(data[f'{i}_{tag}_w'])
            q=arr(b['q'][:,:6]);goal=select_targets(name,b,w)
            raw=pos(goal)-pos(q)
            assert np.max(abs(raw-arr(data[f'{i}_{name}_raw'])))<1.e-9
            # Rebuild targets under the original pre-existing per-step command processing.
            projected=pos(scores(b,goal,w))-pos(arr(b['meas'][:,:6]))
            assert np.max(abs(projected-arr(data[f'{i}_{name}_projected'])))<1.e-9
            lo,hi=a['near']
            if name=='refined':assert np.array_equal(goal[:hi],arr(b['steady'][:hi]))
        compare={}
        for k in ARMS:
            obs=r['models'][k]['near']
            compare[k]=[obs['raw']['mean'],obs['projected']['mean']]
        info=dict(**a,log=h,inputs=v,old=r['old']['changes'],new=r['new']['changes'],
            focus=e['replay'][i]['new']['changes'],at_old=r['old']['at'],at_new=r['new']['at'],
            new_s=r['new']['sec'],near_target=compare)
        if i==0:info['edge']=r['edge']
        rec.append(info)
        total+=n
    assert total==f['n']==2161
    return rec
def motion():
    p=read(D/'paired_roll.json');raw=load(D/'paired_private.pt')
    assert sha(D/'paired_private.pt')==p['sha']
    out=[];pool={k:[]for k in ARMS}
    for i,r in enumerate(p['trials']):
        idx,sel=starts(read(D/'lock.json')['records'][i][3],view(i),6)
        assert int(len(idx))==r['windows']==r['common'] and sum(r['exceptions'])==0
        for name in ARMS:
            key=str(i)+'_'+name+'_'
            src={k[len(key):]:arr(v)for k,v in raw.items()if k.startswith(key)}
            assert np.array_equal(idx,src['start'])and src['ok'].all()
            for tag,subs in sel.items():
                m=merge(src,subs)
                saved=r['segments'][tag][name]
                assert json.loads(json.dumps(m,default=py))==saved
                if tag=='gripped' and i<7:pool[name].append({n:v[subs] for n,v in src.items()})
        d={}
        for label,sub in r['segments'].items():
            keys=ARMS if label in ['gripped','handover']else ['sustain','refined']
            if label in ['handover','closing']and i>1:continue
            if label=='gripped'and i<7:keys=['steady','refined']
            d[label]={k:dynamic(sub[k])for k in keys}
        out.append(dict(i=i,n=r['windows'],valid=r['common'],sections=d))
    for name,v in pool.items():
        data={a:np.concatenate([el[a]for el in v])for a in v[0]}
        m=merge(data,data['ok'])
        assert json.loads(json.dumps(m,default=py))==p['aggregate'][name]
    j=read(D/'response.json')
    assert j['hash']==sha(D/'response_private.pt')
    horizon=[]
    for t in read(D/'horizon.json'):
        if t['h']==6:continue
        horizon.append(dict(i=t['i'],start=t['start'],steps=t['h'],mode=t['mode'],
             x0=t['models']['refined']['start'],end={k:v['end']for k,v in t['models'].items()},
             codes=t['models']['refined']['first'],invalid=sum(z['invalid']for z in t['models'].values())))
    return dict(cases=out,aggregate={k:dynamic(r)for k,r in p['aggregate'].items()},
        horizon=horizon,calibration=dict(samples=j['n'],kernel=j['info'],held6=j['held'][1]['send']))
def run():
    seed(cuda=False)
    meta=audit()
    lock=read(D/'lock.json')
    bundle=read(D/'offline_bundle.json')
    assert all(sha(O/k)==h for k,h in bundle['files'].items())
    assert bundle['code']==sha(D/'offline_export.py')
    assert bundle['n']==2161 and bundle['pick']==read(D/'final_pick.json')['pick']
    r=read(D/'archive_private.json')
    assert max(t for rec in r[:7] for t in rec['max_error'])<1.e-9
    checks=bundle['verification']
    assert sum(r['n']for r in checks)==2161 and not sum(r['goal_diff']+r['arm_diff']for r in checks)
    result=dict(meta=meta,station_digest=hashlib.sha256(json.dumps(lock['station'],sort_keys=True).encode()).hexdigest(),
        candidate=read(D/'final_pick.json')['pick'],duration=bundle['duration'],transport=bundle['gripper'],
        goals=bundle['widths'],step=bundle['frozen_residual_step'],export=checks,
        windows=bundle['n'],station_changes=0,hardware_commands=0,mode='offline only',cases=fixed_check())
    perf=motion()
    train=demo_check()
    stress=dict(input_changes=read(D/'exchange.json'),open=[[x['values'][k]['first']for k in ['None','53.0','54.0','55.0','56.0','57.0']]for x in read(D/'final_aperture.json')],
            views=read(D/'finger_sensitivity.json'),open_motion=[dict(ref=g['ref'],image_count=g['image_count'],
            goals=g['changes'],any=g['any_close'],motion=stats(g['measured']))for g in read(D/'open_motion.json')])
    result['audit_utc']=datetime.now(timezone.utc).isoformat(timespec='seconds')
    assert audit()==meta
    for name,obj in [('evidence',result),('training',train),('motion',perf),('sensitivity',stress)]:
        data=json.dumps(obj,separators=(',',':'),allow_nan=False,default=py)+'\n'
        dest=D/('public_'+name+'.json')
        dest.write_text(data)
        print(name,len(data),sha(dest))
    print('PASS EVIDENCE')
if __name__=='__main__':run()
