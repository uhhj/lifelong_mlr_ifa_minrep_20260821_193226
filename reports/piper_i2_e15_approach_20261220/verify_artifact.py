"""Full image replay using the selected offline artifact and the original classifier.
Never write to, open, or command the console or any hardware.
"""
from archive import *
from field import field_data,forecast,summarize,rnd

def rotation(a,b):
    cos=(np.einsum('...ij,...ij->...',a,b)-1)*.5
    return np.degrees(np.arccos(np.clip(cos,-1,1)))

def failed(n,rec,p,ref):
    # Compare the *single target* to the reference at the same observed depth.
    # This is a positional proxy, not a simulation of the next robot state.
    r=np.where(numpy(ref['sent'])[:,6]==5)[0][0]
    xr,Rr=fk(numpy(ref['q'])[:r,:6])
    q=numpy(rec['q'])[:,:6]
    x,R=fk(q)
    goal,Rg=fk(p)
    m=np.argmin(abs(x[:,None,1]-xr[None,:,1]),axis=1)
    before=np.linalg.norm((x-xr[m])[:,[0,2]],axis=1)
    after=np.linalg.norm((goal-xr[m])[:,[0,2]],axis=1)
    ba=rotation(R,Rr[m]);aa=rotation(Rg,Rr[m])
    def score(ids):
        return dict(n=len(ids),xz_closer=int((after[ids]<before[ids]).sum()),
          angle_closer=int((aa[ids]<ba[ids]).sum()),delta_mm=rnd((before[ids]-after[ids]).mean()),
          delta_deg=rnd((ba[ids]-aa[ids]).mean()),angle_before=rnd(ba[ids].mean()),xz_before=rnd(before[ids].mean()),
          peak_target_dq_deg=rnd(abs(np.degrees(p[ids]-q[ids])).max(0)))
    i,j=[(92,103),(87,99)][n]
    early=np.where((np.arange(len(q))<i)&(x[:,1]>=65)&(x[:,1]<=110))[0]
    mid=np.where((np.arange(len(q))<i)&(x[:,1]>=130))[0]
    return dict(first=score(early),drift=score(mid),critical=score(np.arange(i,j)))
def movement(rec,p):
    q=numpy(rec['q'][:,:6])
    x=fk(q)[0]
    sent=numpy(rec['sent'])
    c,release,grab,drop,push=np.flatnonzero(np.diff(sent[:,6])!=0)+1
    def within(a,b):
        i=np.arange(a,b)
        truth=x[i+3]-x[i]
        v=fk(p[i])[0]-x[i]
        move=np.linalg.norm(truth,axis=1)>1
        ok=(truth*v).sum(1)>0
        # Success trajectory has both retreat and push inside the last stage.
        up=truth[:,2]>2
        advance=truth[:,1]>2
        out=truth[:,1]<-2
        return dict(n=len(i),moving=int(move.sum()),correct=int((move&ok).sum()),
            lift=[int((v[up,2]>0).sum()),int(up.sum())],
            positive_y=[int((v[advance,1]>0).sum()),int(advance.sum())],
            negative_y=[int((v[out,1]<0).sum()),int(out.sum())],
            err_mm=rnd(np.linalg.norm(truth-v,axis=1).mean()),
            err_j46=rnd(np.abs(np.degrees(p[i]-q[i+3]))[:,[3,5]].mean()))
    return {k:within(a,b) for k,a,b in [('approach',0,c),('pull',c,release),
        ('to_cube',release,grab),('carry',grab,drop),('return',drop,push),('close',push,len(q)-3)]}
def condensed(data):
    s=data['p'][:,6]
    return torch.nonzero(s[1:]!=s[:-1]).flatten().numpy()+1

@torch.inference_mode()
def verify():
    setup()
    round_id=sys.argv[1] if len(sys.argv)>1 else '2'
    sel=read(OUT/('selection'+round_id+'.json'))
    name=sel['selected']
    assert sha(OUT/(name+'_best.pt'))==sel['sha']
    profile=merged(name)
    assert all(profile[k]==PROFILE[k]for k in profile if k not in ['checkpoint','sha256'])
    model=I2Ready(profile)
    assert sha(WORK/profile['jaw_step']['path'])==JAW_HASH
    base=field_data()
    original=read(OUT/('field'+round_id+'.json'))
    check=[]
    for i,a in enumerate(base):
        b=capture(i,Log(i),model,cache=False)
        invariant=['q','input','t','sent','stage','logits','z']
        assert all(torch.equal(b[k],a[k])for k in invariant)
        assert torch.equal(b['p'][:,6],a['p'][:,6])
        p=numpy(b['p'][:,:6])
        p0=numpy(a['p'][:,:6])
        repeated=forecast(model.core.net.policy_head.head,a)
        assert np.array_equal(p,repeated)
        summary=summarize(i,b,p)
        # Decode once more from the full image sequence and compare each reported aggregate.
        assert summary==original[name][i]
        if i<2:
            pairs=[failed(i,a,v,base[2]) for v in (p0,p)]
        else:
            pairs=[movement(a,v) for v in (p0,p)]
        steps=condensed(b)
        stamp=numpy(a['t'])
        sent=np.flatnonzero(np.diff(numpy(a['sent'])[:,6])!=0)+1
        assert len(steps)==len(sent)
        diag=dict(n=len(p),head_disagreements=int((b['p'][:,6]!=a['p'][:,6]).sum()),
            changed_arm_targets=int((p!=p0).any(1).sum()),unchanged=invariant,
            arm_parity=True,goals=events(b)['head'],reference=events(b)['actual'],
            goal_delay_ms=rnd((stamp[steps]-stamp[sent])*1.e3,1),old=pairs[0],new=pairs[1])
        check.append(diag)
        # Local-only timeseries for the diagnostic plot, never uploaded.
        q=numpy(a['q'][:,:6]);x=fk(q)[0]
        traces=[np.c_[fk(h)[0]-x,np.degrees(h[:,5]-q[:,5])] for h in (p0,p)]
        save('curve_private_%d.json'%i,rnd(np.c_[stamp,traces[0],traces[1],numpy(b['p'][:,6])],4))
        print('verified',i,len(p),diag['changed_arm_targets'],diag['goal_delay_ms'],flush=True)
    assert unchanged()
    save('verified'+round_id+'.json',dict(selected=name,step=sel['step'],head=sel['sha'],sha=profile['sha256'],
        frozen=FROZEN,transport=PROFILE['gripper_transport'],jaw=JAW_HASH,format='original E15 plus specialization metadata',
        observations=check,peak_mib=torch.cuda.max_memory_reserved()/1048576,station_unchanged=unchanged()))
if __name__=='__main__':verify()
