"""Replay only the locked correction and verify against the previously reconstructed four-stage outputs."""
from field35 import *
from path35 import stress_score,output
def chosen(tag="path"):
    a=read(D/(tag+'_lock.json'))
    f=D/(a['model']+'.pt')
    assert sha(f)==a['sha'] and sha(D/(tag+'_scores.json' if tag=='path'else tag+'_board.json'))==a['validation']
    return torch.jit.load(str(f),map_location='cpu').eval()
def validate(net,tag="path"):
    if tag=="pair":from calibrate35 import risk
    if tag=="stable":from stable35 import robustness as risk
    out={}
    with torch.no_grad():
        for sp in ('val','test','train'):
            a=data(sp)
            r=stress_score(net,a) if tag=="path" else risk(net,a)
            if sp=='val':
                k=read(D/(tag+'_lock.json'))['model']
                assert r==read(D/(tag+'_scores.json' if tag=='path'else tag+'_board.json'))['board'if tag=='path'else 'scores'][k]
            assert np.max(abs(output(net,a)[:,1:]-output(locked(),a)[:,1:]))<1.e-5
            out[sp]=r
            print(sp,'MAE',r['mae'],'counts',r['counts'],r['sensitivity'],flush=True)
    save(tag+'_checks',out)
def restored(i):
    info=read(D/('field_%d.json'%i))
    p=D/('trace_%d.npz'%i)
    assert sha(p)==info['private_digest']
    base=dict(np.load(p,allow_pickle=False))
    return base['base'],base['prev'],{k:info[k] for k in ('input_hash','n','axis_max_rad','logit_max','checked_vs_log','events')}
def again(model,i,net,tag='path'):
    base,old,info=restored(i)
    r=Replay(model,net,tag in ('both','motion'));out=[];tr=[];dt=[];seq=[];q=[];meas=[];times=[];raw=[]
    h=hashlib.sha256()
    for j,(s,args,m,u) in enumerate(scan(i)):
        h.update(args[0].tobytes());t0=time.perf_counter()
        y,trace=r.step(*args)
        times.append((time.perf_counter()-t0)*1000.)
        out.append(y);tr.append(trace);dt.append((m['mono_ns']-s)*1e-9)
        q.append(m['q']);meas.append(m['measured_at_send'])
        seq.append(m['stamp']);raw.append(m['sent'])
    assert h.hexdigest()==info['input_hash']
    out=np.array(out);q=np.array(q);dt=np.array(dt)
    assert np.isfinite(out).all() and set(out[:,6]).issubset(set(WIDTH))
    mode=np.array([v['mode'] for v in tr])
    arm=np.array([v['arm']for v in tr])
    active=arm=='jointview'
    transitions=np.flatnonzero(mode=='release')
    transfer=np.flatnonzero(mode=='transfer')
    first=next((j for j,nm in enumerate(mode)if nm!='base'),len(out))
    diff=abs(out[:first]-base[:first])
    assert np.max(diff,initial=0.)<.00002
    obs=np.array([v['observed_mm']for v in tr])
    travel=np.array([v['span']for v in tr])
    logit=np.array([v['logits']if v['logits']is not None else [-999.,-999.]for v in tr])
    d=pose(out[:,:6])-pose(q[:,:6])
    waiting=mode=='opening'
    def detail(j):return dict(idx=int(j),sec=round(dt[j],4),observed=round(obs[j],3),pull_mm=round(travel[j],3),values=np.round(logit[j],3))
    def segments(y):return [[int(j),round(dt[j],5),y[j]]for j in [0,*changes(y)]]
    info.update(new=decisions(out[:,6],dt),raw=decisions(np.array(raw)[:,6],dt),mode=segments(mode),releases=[detail(j)for j in transitions],
        transfers=[detail(j)for j in transfer],prefix=first,prefix_max=float(np.max(diff,initial=0.)),exact_prefix=int((diff.max(1)==0).sum()),
        original_pick=int(old.sum()),pickup=int(active.sum()),role_identical=int((old==active).sum()),owner=segments(arm)[:20],
        waiting_motion_mm=pct(np.linalg.norm(d[waiting,:3],axis=1))if waiting.sum()else None,pred_ms=pct(times[4:]),
        best=int(np.argmax(logit[:,0])),best_score=float(logit[:,0].max()))
    if i==3:assert h.hexdigest()==read(J/'records.json')['records'][5]['images']
    np.savez(D/(tag+'_%d.npz'%i),base=base,candidate=out,dt=dt,stamp=seq,q=q,meas=meas,mode=mode,active=active,prev=old,obs=obs,
      travel=travel,score=logit,raw=raw,route=[a['part']for a in tr],prior=[a['prior']for a in tr])
    info['private_digest']=sha(D/(tag+'_%d.npz'%i))
    print(i+1,info['new'],info['mode'][:8],'before',first,'handoff',info['transfers'],flush=True)
    save(tag+'_field_'+str(i),info)
    return info

@torch.inference_mode()
def main():
    init()
    torch.set_num_threads(1)
    tag=sys.argv[1]if len(sys.argv)>1 else 'path'
    assert tag in ('pair','path','stable')
    net=chosen(tag)
    validate(net,tag)
    u=read(D/(tag+'_lock.json'))
    assert station()==u['settings']['station']
    model=JointView(read(S/'profiles.json')[ID])
    with torch.jit.optimized_execution(False):
        result=[again(model,i,net,tag) for i in range(4)]
    assert sum(s['n']for s in result)==2526
    assert station()==u['settings']['station']
    save(tag+'_field',dict(locked=u['sha'],trials=result,peak_mib=torch.cuda.max_memory_reserved()//1048576,utc=stamp(),hardware_commands=0))
    print('PASS')
if __name__=='__main__':main()