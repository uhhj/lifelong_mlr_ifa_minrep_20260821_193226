"""Frozen observation replay. A changed command never substitutes for a measurement."""
from correction import *
from motion import coordinated,OpenObserver
from bus import TargetGuardFault
def compare(k,bank):
    d=dict(np.load(root/f'run{k}.npz'))
    q,p,t,starts,writes=(d[u]for u in ('q','p','t','starts','writes'))
    f=files[k-1]
    a=get(f)
    views=rgb(f,a[3][0])
    obs=OpenObserver()
    events=[]
    for i in range(len(t)):
        now=a[2][i]['send_started_ns']*1e-9
        z=obs.update(now,p[i,6],int(d['stamp'][i]),q[i,6],int(d['current'][i]),int(d['status'][i]))
        if z:events.append([i,round(float(t[i]),3),*z,field(q[i,6])])
    assert [b[0]for b in events if b[2]=='edge']==writes.tolist()
    assert all(b[3]==55 for b in events if b[2]=='refresh')
    refs=bank['paths'][:,-1]
    cx,cr=fk(refs)
    med=R.from_matrix(cr).mean().as_matrix()
    out={}
    for name,view,retry,mode in [('M4',0,0,'m4'),('proportional',0,0,'common'),
                                 ('coord',0,0,'coord'),('aligned',1,0,'coord'),('M5',1,1,'coord')]:
        ctl=Correction(bank,q[0],views)
        blocks=[]; errs=[]; clips=[]; turned=[]; local=[]; changed=[]; jaw=0; flags=[]
        for j,(i,end) in enumerate(zip(starts,np.r_[starts[1:],len(t)])):
            # Preserve real chunk offsets and query times including frame skips.
            group=p[i:end]
            pred=ctl.plan(q[i],group,d['wrist'][j],d['kind'][j],d['phase'][j],retry,view)
            for goal in pred[:,6]:ctl.acknowledge(goal)
            jaw+=int(np.sum(pred[:,6]!=group[:,6]))
            changed.append(float(np.max(abs(pred[:,:6]-group[:,:6]))))
            prev=d['sent'][i-1] if i else d['prev']
            initial=prev[:6].copy()
            sent=[]
            for row,l in zip(pred,range(i,end)):
                try:
                    v=coordinated(row,d['measured'][l],prev,d['dt'][l],mode,ctl.urgency if view else 1.)
                except TargetGuardFault:
                    flags.append(l)
                    break
                clips.append(np.max(abs(v-prev[:6]))-np.deg2rad(24)*min(.05,d['dt'][l]))
                prev=np.r_[v,row[6]]
                sent.append(v)
            if len(sent)!=len(group):continue
            if name=='M4':assert np.max(abs(d['sent'][i:end,:6]-sent))<1e-6
            x,r=fk(np.array(sent))
            raw,rot=fk(pred[:,:6])
            z=fk(initial)[0]
            err=np.linalg.norm(x[-1]-raw[-1])
            errs.append(err)
            if i<=writes[1]:
                turned.append(int((raw[-1]-z)@(x[-1]-z)<0))
            local.append(np.max(abs(sent-d['sent'][i:end,:6])))
            rec=dict(i=int(i),dy=field(x[-1,1]-z[1]),raw_y=field(raw[-1,1]-z[1]),
                     xyz=field(x[-1]),angle=field(angle(med,r[-1])),error=field(err),
                     rot1=field(angle(fk(np.load(root/'run1.npz')['q'][130,:6])[1],r[-1])),
                     rod=field(rod(bank['base'],d['wrist'][j])),angle_raw=field(angle(med,rot[-1])),
                     residual=field(ctl.obs),mix=round(ctl.bias,4),
                     distance=field(np.linalg.norm(x[-1]-np.median(cx,axis=0))),
                     sent_diff=field(np.rad2deg(local[-1])))
            blocks.append(rec)
        assert jaw==0 and max(clips)<1e-7
        assert name!='M4' or not flags
        target_ix=[int(starts[np.searchsorted(starts,w,'right')-1]) for w in writes[1::2]]
        out[name]=dict(n=len(blocks),flags=flags,first=blocks[0],
            ctr=[b for b in blocks if b['i']in target_ix],jaw_diff=jaw,
            post_peak_deg=max([b['sent_diff'] for b in blocks if b['i']>=writes[2]] or [0]),
            changed=int(np.sum(np.array(changed)>1e-8)),backwards=sum(turned),
            target_err=stat(errs),max_over_deg=field(np.rad2deg(max(clips))),
            after_grip=max([v for v,i in zip(changed,starts) if i>=writes[2]]or [0]))
        dump(f'local{k}_{name}.json',blocks)
    return dict(view=ctl.initial,events=events,methods=out)
def main():
    bank=dict(np.load(root/'bank.npz'))
    out=[]
    for k in range(1,5):
        v=compare(k,bank)
        print(k,[(n,c['first']['dy'],c['flags'],c['backwards']) for n,c in v['methods'].items()],flush=True)
        out.append(v)
    dump('compare.json',out)
if __name__=='__main__':main()
