"""Causal learned mixing of a frozen M3 and task-specific alternatives."""
from learn import *
from contact import read_context
from support import recover,holding
from scipy.special import expit,softmax
def load_head():
    norm=dict(np.load(here/'normal.npz'))
    net=network(len(norm['center']))
    net.load_state_dict(torch.load(here/'heads.pt',weights_only=True,map_location='cpu'))
    return norm,net.eval()
@torch.inference_mode()
def infer(net,pack):
    norm,model=net
    q=pack['q'].astype(float)
    x,r=fk(q[:,:6])
    st=pack['st'].astype(float)
    v=x-fk(st[:,0,:6])[0]
    # Include only the seven preceding observations and current state.
    low=np.minimum.accumulate(fk(st[:,:,:6].reshape(-1,6))[0][:,1].reshape(-1,8).min(1))
    im=np.array([screen(frame)for frame in pack['screen']])
    feats=features(x,v,st[:,:,6],low,im)
    y=model(torch.tensor((feats-norm['center'])/norm['scale'],dtype=torch.float32)).numpy()
    kind,delivery=read_context(pack,x,v,low)
    return expit(y[:,:8]).astype(float)*delivery[:,None],kind,recover(pack)
def mix(pack,output,front,params):
    rel,kind,pre=output
    weight,power,mem=params
    # A soft, decaying release belief. No lock, forced duration or new thresholds.
    belief=[]
    prev=0.
    for prob in rel:
        v=prob**power
        agreement=np.exp(-np.arange(8)/2)
        fused=v+(1-v)*(.32+.4*agreement)*prev
        fused=fused+mem*(v.mean()-v)*.3
        prev=fused[-1]
        belief.append(fused)
    use=np.asarray(belief)*weight*holding(pack)[:,None]
    # Keep the original post-contact blend for stable holds.
    free=(kind[:,1]+kind[:,2])**4
    empty=kind[:,2]**3
    score=pack['score']
    score=score+free[:,None]*(front[:,:,6]-score)
    score=score*(1-use)*(1-empty[:,None])
    arm=pack['pred'][:,:,:6]
    joints=arm+free[:,None,None]*(front[:,:,:6]-arm)
    # Learned return to the demonstrated pre-grasp in case of an empty grip.
    # No state override or synthetic feedback in the deployed-input replay.
    delta=np.arange(1,9)[None,:,None]/8*pre[:,None,:]*.42
    R=fk(pack['q'][:,:6].astype(float))[1]
    local=delta@R
    retry=np.stack([solve(q[:6],np.c_[d,np.zeros_like(d)])for q,d in zip(pack['q'],local)])
    joints=joints+empty[:,None,None]*(retry-joints)
    joints=arm+.65*(joints-arm)
    return dict(score=score,closed=score>.5,joints=joints,rel=rel,use=use,free=free,empty=empty,post=pack['post']*(1-free))
def baseline(pack):
    return dict(score=pack['score'],closed=pack['score']>.5,joints=pack['pred'][:,:,:6],post=pack['post'])
def evaluate(pack,k,pr):
    m=marks[k]
    hand=m['close']
    cube,held,_,_,drop=m['second']
    ix=pack['ix']
    j=(ix[:,None]+np.arange(8)).ravel()
    closed=pr['closed'].ravel()
    real=np.isin(phase(m,j),[1,2,4,5,7])
    edges=(np.diff(j)==1)&(closed[1:]!=closed[:-1])
    events=j[1:][edges&~closed[1:]]
    window=events[(events>held)&(events<m['push'])]
    keep=(j>=held)&(j<drop-12)
    place=(j>=drop)&(j<min(m['push'],drop+24))
    early=(j>=hand-40)&(j<held)
    raw=baseline(pack)
    pos=fk(pr['joints'].reshape(-1,6))[0]
    prior=fk(raw['joints'].reshape(-1,6))[0]
    diff=np.linalg.norm(pos-prior,axis=1)
    return dict(blocks=len(ix),release=int(window[0]-drop)if len(window) else None,
        early_drop=int((~closed[keep]).sum()),carry_n=int(keep.sum()),release_open=int((~closed[place]).sum()),
        release_n=int(place.sum()),front_changes=int((closed[early]!=raw['closed'].ravel()[early]).sum()),
        front_wrong=int((closed[early]!=real[early]).sum()),change_mm=float(diff.max()),
        carry_mm=float(diff[keep].max()) if keep.any() else None,
        push_wrong=int((closed[j>=m['push']]!=real[j>=m['push']]).sum()),
        all_wrong=int((closed!=real).sum()))
def aggregate(data):
    totals={k:sum(r[k]for r in data) for k in ['early_drop','carry_n','release_n','release_open',
        'front_changes','front_wrong','push_wrong','all_wrong','blocks']}
    e=[r['release']for r in data]
    totals.update(events=e,max_mm=round(max(r['change_mm'] for r in data),5),
        carry_mm=round(max(r['carry_mm'] or 0 for r in data),5))
    # Validation favors protecting the carried object over a few frames of timing.
    cost=sum(35 if v is None else abs(v)for v in e)+totals['early_drop']*5+totals['front_changes']*3
    cost+=.65*(totals['release_n']-totals['release_open'])+.25*totals['all_wrong']
    totals['cost']=round(cost,4)
    return totals
def choices():
    return {f'W{w}_P{p}_H{h}':(w,p,h)for w in (.8,1.) for p in (.8,1.4,2.3) for h in (.5,1.)}
def compare(which):
    net=load_head()
    grid=choices() if which=='val' else {'M4':rd(here/'m4_selection.json')['params']}
    report={n:[]for n in ['M3',*grid]}
    for k,m in enumerate(marks):
        if m['split']!=which:continue
        pack=episode(k)
        output=infer(net,pack)
        front=np.load(here/f'front{k}.npy')
        report['M3'].append(evaluate(pack,k,baseline(pack)))
        for n,params in grid.items():
            pr=mix(pack,output,front,params)
            report[n].append(evaluate(pack,k,pr))
    table={n:aggregate(r)for n,r in report.items()}
    if which=='val':
        best=min(grid,key=lambda n:table[n]['cost'])
        dump('m4_selection.json',dict(name=best,params=grid[best],table=table))
        print(best,table['M3'],table[best],flush=True)
    else:
        dump('m4_test.json',dict(summary=table,episodes=report))
        print(table,flush=True)
if __name__=='__main__':
    compare('val')
    compare('test')
