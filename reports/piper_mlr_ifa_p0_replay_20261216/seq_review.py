from temporal import *
from compare import timing
def field(task,tag,i,methods,t):
    d=np.load(D/(tag+f'_run{i}.npz'))
    q=d['q'].astype(float)
    same=tag==RUNS[i][0]+'_'+str(RUNS[i][1])
    raw=d['reference'] if same else d['pred']
    assert len(t)==len(q)
    out=dict(n=len(t),source=same,checkpoint=tag)
    # Report both unquantized targets and the exact field baseline where available.
    out['continuous']=[round(float(raw[0,6]),3),round(float(raw[:,6].min()),3),round(float(raw[:,6].max()),3),int(np.sum(raw[:,6]<q[:,6]-1))]
    if same:
        out['batch_agreement']=int(np.sum((d['pred'][:,6]<50)==(raw[:,6]<50)))
    z=geo.fk(q[:,:6])[0]
    # Use exactly the same timestamps across all methods, including failed attempts.
    mid={1:2.8,2:3.15,3:2.165,4:2.166,5:3.263,7:3.205,9:3.898,11:2.165,12:2.362}.get(i)
    for k,c in methods.items():
        y=predict(tag,c,d['features'],q,np.zeros(len(q)),np.arange(len(q)))
        _,arms,jaws=decode(q,raw,y)
        cl=jaws['classification']
        delta=arms[c['arm']][0]-z
        jj=np.where(cl)[0]
        stats=dict(first=round(float(t[jj[0]]),3) if len(jj) else None,
                   early=int(cl[t<=1].sum()),switches=int(np.sum(cl[1:]!=cl[:-1])),n_closed=len(jj))
        if mid:
            ap=(t>=mid-.50)&(t<=mid)
            near=(t>=mid-.25)&(t<=mid+.35)
            late=(t>=mid+.50)&(t<=mid+1.0)
            if i in (7,9,11,12):
                j=np.where(np.diff(d['reference'][:,6]<50))[0][-1]+1
                mid=t[j]
                late=(t>=mid+.50)&(t<=mid+1.0)
            stats.update(pre_xyz=np.round(delta[ap].mean(0),2).tolist(),closed_near=int(cl[near].sum()),near=int(near.sum()))
            if late.any():
                pulling=(cl&(-delta[:,1]>1))[late]
                streak=max((b-a for a,b in np.flatnonzero(np.diff(np.r_[False,pulling,False])).reshape(-1,2)),default=0)
                stats.update(n=int(late.sum()),closed=int(cl[late].sum()),out_mm=round(float(-delta[late,1].mean()),2),pull=int(pulling.sum()),longest=int(streak))
            if i==4:
                stats.update(open_last_half=int((~cl[t>t[-1]-.5]).sum()))
        out[k]=stats
    return out

def main():
    torch.set_num_threads(2)
    tags=sorted(set(k+'_'+str(e)for k,e in RUNS.values()))
    choices={k:select(k) for k in tags}
    picks={task:min((m['best']['cost'],tag) for tag,m in choices.items() if tag.startswith(task))[1] for task in NAMES}
    lock=dict(choices=choices,picks=picks,hash={k:sha(D/f'{k}_seq.json') for k in tags})
    if not (D/'seq_lock.json').exists():save(D/'seq_lock.json',lock)
    assert lock==read(D/'seq_lock.json')
    test={}
    for tag in tags:
        task=tag.split('_')[0]
        s=source(task)
        d=np.load(D/f'{tag}.npz')
        ids=slice(sum(d['splits'][:2]),None)
        ix=d['idx'][ids]
        x=d['features'][ids]
        q=s[0][ix]
        methods={}
        for n,c in choices[tag].items():
            y=predict(tag,c,x,q,s[3][ix],ix)
            m=metrics(task,ix,s,d['pred'][ids].astype(float),y)
            methods[n]=dict(arm=m['arm'][c['arm']],jaw=m['jaw']['classification'],pair=m['pair'].get(c['arm']+'_classification'))
        test[tag]=methods
    save(D/'seq_test.json',test)
    rec={}
    for i,(task,e) in RUNS.items():
        t=timing(i)
        rec[i]={tag:field(task,tag,i,choices[tag],t)for tag in tags if tag.startswith(task)}
    save(D/'seq_field.json',rec)
    print('complete',picks)
if __name__=='__main__':main()
