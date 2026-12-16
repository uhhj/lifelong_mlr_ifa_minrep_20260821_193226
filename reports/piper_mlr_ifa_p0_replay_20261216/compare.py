"""Lock on validation per source and task, then score disjoint test and 13 private archives."""
from fit_heads import *
def arm_cost(x):
    return (1-x['approach_dir'])*2+x['alignment_mm']/6+x['full_mm']/10+x['release_motion_mm']/10+x['rotation_deg']/3+2*(1-x.get('outward',1))
def jaw_cost(x):
    return (x['close'][2]+x['release'][2])/300+3*(1-x['hold'])+3*x['early']+1-x['accuracy']
def choose(tag):
    items=read(D/(tag+'_val.json'))['val']
    combos=[]
    for e,m in items.items():
        for a,arm in m['arm'].items():
            for j,jaw in m['jaw'].items():
                ok,n=m['pair'].get(a+'_'+j,[1,1])
                cost=arm_cost(arm)+jaw_cost(jaw)+3*(1-ok/n)
                combos.append((round(cost,7),int(e),a,j))
    def best(a=None,j=None):
        c,e,h,g=min(x for x in combos if (a==None or a==x[2]) and (j==None or j==x[3]))
        return dict(risk=c,epoch=e,arm=h,jaw=g)
    out={k:best(a,j)for k,a,j in [('base','raw','binary'),('grip','raw','classification'),('joint','joint','classification'),('tool','tool','classification'),('selected',None,None)]}
    return out
def infer(tag,x,e):
    obj=torch.load(D/f'{tag}_adapter{e}.pt',map_location='cpu',weights_only=True)
    net=Heads(x.shape[1])
    net.load_state_dict(obj['net'])
    with torch.no_grad():
        out=net.eval()((torch.tensor(x,dtype=torch.float32)-obj['mean'])/obj['std'])
    return out.numpy()*np.r_[obj['scale'].numpy(),1.]
def checked(task,tag,methods):
    data=source(task)
    d=np.load(D/(tag+'.npz'))
    sl=slice(sum(d['splits'][:2]),None)
    ix=d['idx'][sl]
    raw=d['pred'][sl].astype(float)
    feat=d['features'][sl]
    out={}
    val=read(D/(tag+'_val.json'))['val']
    def extract(metrics,c):
        return dict(arm=metrics['arm'][c['arm']],jaw=metrics['jaw'][c['jaw']],pair=metrics['pair'].get(c['arm']+'_'+c['jaw']))
    for name,c in methods.items():
        pred=infer(tag,feat,c['epoch'])
        score=metrics(task,ix,data,raw,pred)
        out[name]=dict(val=extract(val[str(c['epoch'])],c),test=extract(score,c))
    return out
def timing(i):
    f=sorted((M/'policy_runs').glob('20261216_*.jsonl'))
    def exe(p):
        if p.stem<'20261216_223500' or p.stem>'20261216_230400_2927616_B3-MLR-IFA-E10-20261216':return None
        r=[json.loads(l)for l in p.read_bytes().splitlines()]
        if not any(e['event']=='start' for e in r):return None
        s=next(e['mono_ns'] for e in r if e['event']=='start')
        return np.array([(e['send_started_ns']-s)/1e9 for e in r if e['event']=='prediction' and e.get('mode')=='execute'])
    times=[t for t in map(exe,f) if t is not None and len(t)>0]
    assert len(times)==13
    return times[i-1]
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
        y=infer(tag,d['features'],c['epoch'])
        _,arms,jaws=decode(q,raw,y)
        cl=jaws[c['jaw']]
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
    tags=list(dict.fromkeys(k+'_'+str(e)for k,e in RUNS.values()))
    lock={tag:choose(tag) for tag in tags}
    picks={task:min((m['selected']['risk'],tag) for tag,m in lock.items() if tag.startswith(task))[1] for task in NAMES}
    state=dict(choices=lock,task=picks,source={tag:sha(D/(tag+'_val.json')) for tag in tags})
    if not (D/'lock.json').exists():save(D/'lock.json',state)
    assert read(D/'lock.json')==state
    scores={tag:checked(tag.split('_')[0],tag,lock[tag])for tag in tags}
    save(D/'test.json',scores)
    fieldlog={}
    for i,(task,e) in RUNS.items():
        t=timing(i)
        fieldlog[i]={tag:field(task,tag,i,lock[tag],t) for tag in tags if tag.startswith(task)}
    save(D/'field.json',fieldlog)
    assert sum(r[k+'_'+str(e)]['n'] for i,r in fieldlog.items() for k,e in [RUNS[i]])==1937
    print('complete',picks)
if __name__=='__main__':main()
