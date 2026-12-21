"""Conditional sensitivity to two real jaw histories or unchanged feedback. The world trajectory is fixed."""
from paired_path import *
def profile35(i):
    p,_=record(i);m=[s for s in rows(p)if s.get('sent')]
    j={1:560,3:210}[i]
    w=m[j]['pika_17_dispatch']['usb_written_ns']
    assert m[j]['sent'][6]==55 and m[j-1]['sent'][6]==5.
    q=np.array([[(a['measured_at_send_ns']['gripper_ns']-w)*1.e-9,a['measured_at_send'][6]]for a in m[j:j+101]])
    assert (q[-1,1]>50.)and (np.diff(q[:,0])>=0).all()
    return q[:,0],q[:,1]
def case(model,net,i,donor,tag):
    path=D/(tag+'_%d.npz'%i)
    f=read(D/(tag+'_field_%d.json'%i))
    assert sha(path)==f['private_digest']
    v=dict(np.load(path));tr=v['candidate'];entry=f['releases'][0]['idx']
    sim=Replay(model,net,tag=='motion')
    response=profile35(donor)if donor is not None else None
    onset=None;sw=None;current=None;rows35=[];goal=[];tt=[];width=[];err=[];labels=[]
    for j,(s,args,u,rec)in enumerate(scan(i)):
        pix,req,times,seq=args
        if onset is not None:
            def measurement(t):
                lag=(t-onset)*1.e-9
                if response is None:return current
                x,y=response
                progress=(np.interp(lag,x,y)-y[0])/(55.-y[0])
                return float(current+progress*(55.-current))
            for row,w in zip(req['state_rows'],times):
                if w>onset:row[6]=measurement(w)
            req['q']=req['q'][:6]+[req['state_rows'][-1][6]]
        pred,ev=sim.step(*args)
        if j<=entry:
            err.append(np.max(abs(pred-tr[j])))
        if ev['mode']=='release':
            assert j==entry and onset is None
            onset=u['mono_ns'];current=ev['observed_mm']
        if onset is None:continue
        sec=(u['mono_ns']-onset)*1e-9
        if ev['mode']=='transfer'and sw is None:sw=len(tt)
        tt.append(sec);goal.append(pred[-1]);width.append(ev['observed_mm']);labels.append(ev['arm'])
        rows35.append(np.stack([pred[:6],np.asarray(u['q'][:6])]))
        if sec>=2.75:break
    assert max(err)<1e-5 and onset
    motion=np.stack(rows35)
    d=pose(motion[:,0])-pose(motion[:,1])
    t=np.array(tt);a=np.array(width);loaded=a<=current+1.
    assert loaded.any()
    def first(z):
        ids=np.flatnonzero(z)
        return round(float(t[ids[0]]),4) if len(ids)else None
    transfer=None if sw is None else round(float(t[sw]),4)
    record35=dict(episode=i+1,feedback={'1':'field2','3':'M7','None':'unchanged'}[str(donor)],entry=entry,
      release=round(float(v['dt'][entry]),4),prefix=max(err),samples=len(tt),start_mm=round(float(current),3),
      first_change=first(~loaded),over_50=first(a>=50.),to_pick=transfer,transfer_width=round(float(a[sw]),3)if sw is not None else None,
      early_pick=int(sum(loaded&(np.array(labels)=='jointview'))),while_clamped=int(loaded.sum()),
      lateral_p95=round(float(np.percentile(abs(d[loaded,0]),95)),4),vertical_p95=round(float(np.percentile(abs(d[loaded,2]),95)),4),
      toward_p95=round(float(np.percentile(abs(d[loaded,1]),95)),4),max_motion=round(float(np.linalg.norm(d[loaded,:3],axis=1).max()),4),
      prior_grasp_count=int(sum(np.array(goal)[:sw]!=55.)),grip=decisions(np.asarray(goal),tt))
    print(i+1,donor,record35,flush=True)
    return record35
@torch.inference_mode()
def main():
    tag=sys.argv[1]
    init();torch.set_num_threads(1)
    assert tag in ('pair','path','stable','motion')
    net=chosen(tag)
    model=JointView(read(S/'profiles.json')[ID])
    out=[]
    with torch.jit.optimized_execution(False):
        for i in (1,2):
            for j in (3,1,None):
                out.append(case(model,net,i,j,tag))
    save(tag+'_response',dict(experiments=out,scope='fixed recorded joints, both images, time; changed 8-frame jaw history only',
       model=read(D/(tag+'_lock.json'))['sha'],peak_mib=torch.cuda.max_memory_reserved()//1048576))
    print('PASS')
if __name__=='__main__':main()