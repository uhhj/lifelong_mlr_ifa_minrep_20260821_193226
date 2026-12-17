from score import pred
from inputs import *
from i1_native_can import bounded_i1_target
from bus import TargetGuardFault
stamp=cache('stamps_ns')
dur=np.array([(stamp[m['stop']-1]-stamp[m['second'][0]])*1e-9 for m in train])
uv=dataset()['uv'][[i for i,m in enumerate(marks)if m['split']=='train']]
def analyze(k):
    t,q,p,a,h,ids=field_obs(k-1)
    key='r'+str(k)
    loc=np.load(root/f'field{k}.npz')['uv']
    near=np.linalg.norm(uv-loc,axis=1).argmin()
    dem=train[near]
    point=positions([dem['second'][0]])[0]
    out=dict(n=len(q),blocks=len(ids),uv=field(loc),ref_rank=dem['rank'],ref_xyz=field(point),
        ref_pixels=field(np.linalg.norm(uv[near]-loc)))
    for name in ['old','candidate']:
        data=pred(key,name)
        flag=data['closed'].ravel()[:len(t)]
        poses=data['rel']
        assert np.array_equal(ids,data['ix'])
        switches=np.flatnonzero(np.diff(flag.astype(int),prepend=0))
        release=next(int(j)for j in switches if j>180 and not flag[j])
        during=(switches>release)&(switches<300)&flag[switches]
        xyz,rot=fk(q[ids,:6])
        target=xyz+(rot@poses[:,-1,:3,None]).squeeze(-1)
        r=dict(edges=[[int(i),round(float(t[i]),4),int(flag[i])] for i in switches],
            release=release,bounces=int(during.sum()),bounce_frames=int(flag[release:300].sum()))
        olderr=[]
        faults=[]
        checks=[]
        for j,i in enumerate(ids):
            arm=solve(q[i,:6].astype('f'),poses[j])
            prev=a[i-1]['sent'] if i else a[0]['sent']
            for ii in range(i+int(i==0),min(i+8,len(q))):
                goal=list(arm[ii-i])+[5. if flag[ii] else 55.]
                dt=(a[ii]['mono_ns']-a[ii-1]['mono_ns'])*1e-9
                try:
                    prev=bounded_i1_target(goal,a[ii]['measured_at_send'],prev,dt,b3_tracking=True,arm_only=True)+goal[6:]
                except (ValueError,TargetGuardFault):
                    faults.append(int(ii))
                    break
                olderr.append(np.max(abs(np.array(prev[:6])-a[ii]['sent'][:6])))
            if 328<=i<=376:
                end=fk(np.array(prev[:6]))[0]
                checks.append([int(i),field(target[j]),field(end)])
        r.update(n_checked=len(olderr),faults=faults,max_difference_from_sent_rad=float(max(olderr)))
        if k!=3:
            close=next(int(j)for j in switches if j>=300 and flag[j])
            r.update(close=close,at=round(float(t[close]),4),to_end=round(float(t[-1]-t[close]),4),
                expected_s=stat(t[close]+dur),within18=int((t[close]+dur<=18).sum()),targets=checks,
                last_width=field(q[-1,6]),last_intent=int(flag[-1]))
            if name=='candidate':
                r.update(goal=field(data['goal'][0]),last_empty=round(float(data['stage'][-1,8]),5),
                    last_block_width=field(q[ids[-1],6]),last_block_observed=int(len(t)-ids[-1]))
        out[name]=r
    if k!=3:
        b,c=[np.array([[x,y] for i,x,y in out[n]['targets']])for n in ['old','candidate']]
        out.update(change=field((c-b).mean(0)),dist_to_ref_before=field(np.linalg.norm(b[:,:,:2]-point[:2],axis=2).mean(0)),
            dist_to_ref_after=field(np.linalg.norm(c[:,:,:2]-point[:2],axis=2).mean(0)))
    return out
if __name__=='__main__':
    trials={str(k):analyze(k)for k in [2,4,3]}
    high=max(trials[k][n]['at']for k in ['2','4']for n in ['old','candidate'])+max(dur)
    save('field.json',dict(trials=trials,reference_s=stat(dur),train_pixels=stat(uv),
        analysis_horizon_s=math.ceil(high),max_combined_s=round(float(high),3)))
