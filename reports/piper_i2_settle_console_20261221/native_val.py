"""Trace the installed single-window implementation on the unmodified validation images.
Store feature arrays only in private local storage for paired precision attribution.
"""
from validate import *
from i1_eef_ik import fk
@torch.inference_mode()
def validation(model,timing):
    inc=ROOT.parent/'incremental_i2_original_20261217'
    cache=s.parent.parent/'offline_diagnostics/i2_ode_wrist_20261216/cache'
    z=np.load(inc/'windows.npz')
    w=z['I2_val']
    assert tensorhash(w)==read(BASE/'preview_oracle.json')['index']
    q=np.vstack([np.load(cache/'state.npy'),z['I2_extra']])
    rgb=np.load(cache/'images.npy',mmap_mode='r')
    prefix=np.load(cache/'prefix.npy',mmap_mode='r').reshape(-1,2,3,144,192)
    stamps=np.load(cache/'stamps_ns.npy')
    meta=read(cache/'metadata.json')
    n=len(rgb);goals=[];results=[];xyz=[];stages=[];mixtures=[];logits=[]
    oracle=read(ROOT/'oracle.json')
    assert digest(ROOT/'oracle_private.npz')==oracle['digest']
    db=np.load(ROOT/'oracle_private.npz')
    proof=read(s/('verified-'+REF+'.json'))
    src=BUNDLE/'frozen_val.pt'
    assert digest(src)==read(BUNDLE/'frozen_val.json')['private']
    orig=torch.load(src,weights_only=True,map_location='cpu',mmap=True)
    trace={k:[] for k in ('x','f','t','visual','geom','components','active','proposal','elapsed')}
    for ep in meta['episodes']:
        if ep['split']!='val':continue
        model.reset_history();sess=viewer()
        ids=np.flatnonzero((w[:,-1]>=ep['start'])&(w[:,-1]<ep['stop']))
        assert ids[0]==len(goals)
        widths=[]
        for j in ids:
            row=w[j]; t=int(row[-1])
            im=rgb[row] if row[0]<n else np.concatenate([prefix[row[:-1]-n],rgb[t:t+1]])
            ts=stamps[row] if row[0]<n else stamps[t]+np.arange(-7,1)*33333333
            seq=[(a,a)for a in range(t-7,t+1)]
            states=q[row].tolist()
            req=dict(q=states[-1],state_rows=states,execution=0,mode_at_query='preview')
            arm,goal=infer(model,sess,im.transpose(0,1,3,4,2),req,list(map(int,ts)),seq,timing)
            x,f,sec,memory=model.first._input()
            vals=(x[0],f[0],sec[0],model.core.visual[0],model.context.geo[0])
            for k,b in zip(('x','f','t','visual','geom'),vals):trace[k].append(b.cpu().numpy().copy())
            trace['components'].append(int(model.trace['component']))
            trace['active'].append(bool(model.transferred))
            trace['proposal'].append(model.trace.get('sustain_proposal',arm))
            trace['elapsed'].append(timing[-1])
            widths.append(goal);xyz.append(arm)
            stages.append(model.trace['m6_stage'])
            mixtures.append(model.trace['settle_weights'])
            logits.append(model.trace['jaw_logits'])
        delta=np.max(np.abs(db['axes'][ids]-np.asarray(xyz)[ids]),axis=1)
        q0=np.stack(trace['x'][-len(ids):])
        dx=abs(q0-orig['x'][ids].numpy())
        print('episode',len(results)+1,'diff',float(delta.max()),'where',int(delta.argmax()),'count',int((delta>1.e-6).sum()),'feat',[(l,float(dx[:,l:r].max()))for l,r in [(0,1536),(1536,1542),(1542,2054),(2054,3078),(3078,4102),(4102,4158)]],flush=True)
        goals+=widths
        results.append(dict(rank=ep['reverse_rank'],n=len(ids),counts=[widths.count(t)for t in (5,30,55)]))
        print('validation',len(results),len(goals),flush=True)
    assert [r['n'] for r in results]==[r['n']for r in proof['windows']] and len(goals)==3408
    fingerprint=tensorhash(np.asarray(goals,dtype='<i8'))
    delta=abs(np.asarray(xyz)-db['axes'])
    mx=float(np.max(delta));mp=float(np.max(abs(np.asarray(mixtures)-db['p'])))
    dz=float(np.max(abs(np.asarray(logits)-db['logits'])))
    print('validation deviations',mx,mp,dz,sum(db['w']!=goals),sum(db['phase']!=stages),flush=True)
    phase=tensorhash(np.asarray(stages,dtype='<i8'))
    assert phase==oracle['stage'] and fingerprint==oracle['goals'] and [j['counts']for j in results]==oracle['episode_counts']

    trace.update(axes=xyz,width=goals,stages=stages,mix=mixtures,logits=logits)
    pp=ROOT/'native_val_private.npz'
    with pp.open('xb')as o:np.savez(o,**trace)
    err=np.linalg.norm(fk(np.asarray(xyz))[0]-fk(db['axes'])[0],axis=1)
    d=delta.max(1)
    return dict(windows=results,targets=fingerprint,axes=tensorhash(np.asarray(xyz)),phase_hash=phase,
                max_error_rad=mx,max_probability_error=mp,max_logit_error=dz,original_cache_pass=bool(mx<1.e-6 and mp<1.e-4 and dz<.002),
                private=digest(pp),cache_ee_mm=np.percentile(err,[50,90,95,99,100]).tolist(),
                cache_rows_over_1mm=int(sum(err>1.)),cache_rows_over_1urad=int(sum(d>1.e-6)),
                cache_rows_over_0_1deg=int(sum(d>np.deg2rad(.1))),early_drift=float(np.max(d[~np.array(trace['active'])])))
@torch.inference_mode()
def audit():
    cv2.setNumThreads(1);torch.set_num_threads(2)
    assert cfg==check_base(s) and check_entry(s)==47 and action=='installed'
    before=all_hash(s)
    model=runner.load_policy(cfg)
    assert type(model)==settle_predictor.SettleHeld
    pipeline=transport(model,Recorded(0).payload(0))
    assert packet_test(s)==ref['packet'] and dispatch_test(cfg,None)==ref['goals']
    smoke=replay(model,[],True)
    timing=[]
    result=validation(model,timing)
    assert all_hash(s)==before
    metrics=dict(n=len(timing),profile=ID,source=digest(Path(__file__)),registry=before[REG],
                 runner=before[RUN],adapter=before[MODULE],execution='mock',hardware_commands=0,
                 decoded_mm=ref['packet'],dispatch_mm=ref['goals'],pipeline=pipeline,
                 duration=cfg['duration'],latency_ms=np.percentile(timing,[50,95,99,100]).round(4).tolist(),**result)
    record(ROOT/'native_val.json',metrics)
    print('saved',metrics['cache_ee_mm'],metrics['early_drift'],flush=True)
if __name__=='__main__':audit()
