from regular import *
import runner
@torch.inference_mode()
def anchors():
    results={}
    model=runner.load_policy(runner.PROFILES[N])
    data=dict(np.load(D/'test.npz'))
    ids=data['ix']
    lookup={i:j for j,i in enumerate(ids)}
    base=[];hits=[]
    for m in marks:
        if m['split']!='test':continue
        model.reset_history()
        for i in range(m['start']+7,m['stop']-8,8):
            model.rows=state[i-7:i+1].copy()
            y=model._rollout(images[i-7:i+1].copy()[None],state[i].copy(),state[i].copy())
            for j,g in enumerate(y[:,6]):
                model.corrector.acknowledge(g)
                model.post.close_history.append(bool(model.original[j]))
            if i in lookup:
                hits.append(lookup[i]);base.append(y[:,:6])
    hits=np.array(hits)
    x,r=fk(data['q'][hits])
    ref=relative(x,r,np.array(base))
    def measure(a):
        lab=data['meas'][hits];phase=data['phase'][hits]
        delta=(a-lab)
        err=np.linalg.norm(delta[:,:,:3]*40,axis=2)
        ang=np.linalg.norm(delta[:,:,3:]*.18,axis=2)*180/np.pi
        forward=(phase==2)&(lab[:,-1,1]>.1)
        return dict(n=len(a),mm=round(float(err.mean()),3),rot_deg=round(float(ang.mean()),3),
            mm_by_phase=field([err[phase==k].mean()for k in range(4)]),
            push_total=int(forward.sum()),forward=int((a[forward,-1,1]>0).sum()),
            push_y_mm=round(float(abs(delta[forward,-1,1]*40).mean()),3))
    results['common']={'M6':measure(ref)}
    for key in ['cmd','meas']:
        results['common'][key]=measure(np.load(D/(key+'_held.npz'))['out'][hits])

    vals=np.load(D/'ref7.npz')['ref']
    w=rd(D/'fit7.json')['chosen']
    ratio,rate=w['ratio'],w['rate']
    row={m['rank']:record(m)for m in marks if m['split']=='test'}
    qs=state[data['ix'][hits,None]+np.arange(-7,1)].astype(float)
    raw=np.load(D/'meas_held.npz')['out'][hits]
    rel=np.concatenate([40*raw[:,:,:3]@r,.18*raw[:,:,3:]],axis=2)
    joint=[]
    for z,h in enumerate(hits):
        d=row[data['rank'][h]]
        v=d['q'][:,6]
        opening=np.maximum.accumulate(np.clip((v-v[0])/max(1e-6,55.-v[0]),0.,1.))
        j=data['ix'][h]-data['landmark'][h,0]
        t=clock7(d,opening)[j]
        new=mix(solve(qs[z,-1,:6],rel[z]),t,ratio,rate,vals)
        joint.append(base[z]+opening[j]*(new-base[z]))
    results['common']['mixed']=measure(relative(x,r,np.array(joint)))
    put('anchors.json',results['common'])
def continuity(x,t):
    j=int(np.argmax(x[:,1]-np.minimum.accumulate(x[:,1])))
    i=int(np.argmin(x[:j+1,1]))
    v=np.diff(x[i:j+1,1])
    return dict(advance_steps=int((v>0).sum()),total=j-i,seconds=f(t[j]-t[i]),back_mm=f(-v[v<0].sum()),end_z=f(x[-1,2]),retreat_y=f(x[j,1]-x[-1,1]))
@torch.inference_mode()
def examine(net,k,name,gain,ref,ratio,rate):
    d=dict(np.load(D/f'field_{k}.npz'))
    u,w=post_info(d)
    clock=clock7(d,w)
    t=d['t']
    if u==len(t):return dict(changed=False)
    q=d['q'].copy();p=d['sent'].copy();steps=d['starts'];angles=[]
    a=np.searchsorted(steps,u)
    begin=steps[a]
    variant=(name!='M6')
    if not variant:
        net.reset_history()
        pack=dict(np.load(D/f'frames{k}.npz'))
    flags=[];end=len(t);observed=[];ph=[]
    for h,(i,j)in enumerate(blocks(d)):
        if variant and i<begin:continue
        if not variant and pack['reset'][h]:net._discard_plan()
        ob=q[i].astype('f')
        rows=d['states'][h].copy()
        if i>begin:
            count=min(i-begin,8)
            rows[-count:,:6]=q[i-count+1:i+1,:6]
        if not variant:
            net.rows=rows.astype('f')
            chunk=net._rollout(pack['images'][h:h+1],ob,ob)
            weight=net.info['m5_weight']
            if i<begin:
                assert abs(chunk[d['offset'][i:j]]-d['raw'][i:j]).max()<1e-5
        else:
            m=memory(fk(q[u:i+1,:6])[0])[-1:]
            val,aux=expert(net,d['im'][h:h+1],repair(rows)[None],m,ob[None])
            val[0]=mix(val[0],clock[i],ratio,rate,ref)
            ph.append([int(i),int(aux[0,:4].argmax())])
            weight=d['weight'][i]
        for l in range(i,j):
            off=d['offset'][l]
            if not variant:
                net.post.close_history.append(bool(net.original[off]))
                net.corrector.acknowledge(chunk[off,6])
                if i<begin:continue
                row=chunk[off].copy()
            else:
                row=d['raw'][l].copy()
                row[:6]+=w[i]*(val[0,off]-row[:6])
            row[6]=d['raw'][l,6]
            measured=q[l].copy()
            measured[6]=d['meas'][l,6]
            try:target=native(row,q[l],p[l-1],measured,d['dt'][l],weight)
            except TargetGuardFault:
                end=l;flags.append(int(l));break
            p[l,:6]=target
            angles.append(np.rad2deg(row[4]))
            if l+1<len(t):
                q[l+1,:6]=q[l,:6]+gain*(p[l,:6]-q[l,:6])
        if flags:break
    x=fk(q[u:end,:6])[0]
    rise=arc(x)
    result=dict(changed=True,n=len(x),guard=flags,travel=rise[0],before=rise[1],after=rise[2],raw5max=f(max(angles)),lift=f(x[:,2].max()),low_z=f(x[:,2].min()),peak_y=f(x[:,1].max()),
        max_step=f(np.max(abs(np.diff(p[u:end,:6],axis=0)))*180/np.pi),
        path=field(x[::30]))
    if ph:result['phases']=[a for j,a in enumerate(ph) if j==0 or ph[j-1][1]!=a[1]]
    return dict(**continuity(x,t[u:end]),travel=rise[0])

if __name__=='__main__':
    anchors()
    w=rd(D/'fit7.json')['chosen']
    ref=np.load(D/'ref7.npz')['ref']
    stats={}
    for name in ['M6','mixed']:
        net=runner.load_policy(runner.PROFILES[N]) if name=='M6' else restored('meas')
        runs=[]
        for k in range(1,10):
            row=examine(net,k,name,.26,ref,w['ratio'],w['rate'])
            cmp=rd(D/'sensitivity_v2.json')['M6']['0.26'][k-1]if name=='M6'else rd(D/'regular.json')[k-1]['0.26']
            assert row.get('travel')==cmp.get('travel')
            runs.append(row)
        stats[name]=runs
        put('continuity.json',stats)
        print(name,'checked',flush=True)
        del net
