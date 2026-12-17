"""Evaluate changes by phase and recovery sensitivity on unseen-width variants."""
from m4 import *
def review():
    net=load_head()
    params=rd(here/'m4_selection.json')['params']
    counts={label:dict(total=0,changed=0,before=0,after=0)for label in ['handle','pull','cube','carry','release','push']}
    sims=[]
    for k,m in enumerate(marks):
        if m['split']!='test':continue
        pack=episode(k)
        front=np.load(here/f'front{k}.npy')
        t=pack['ix'][:,None]+np.arange(8)
        a=baseline(pack)
        b=mix(pack,infer(net,pack),front,params)
        target=np.isin(phase(m,t),[1,2,4,5,7])
        cube,stable,_,_,drop=m['second']
        cut=[m['start'],m['hold'],m['release'],stable,drop-12,m['push'],m['stop']]
        for rec,lo,hi in zip(counts.values(),cut,cut[1:]):
            sl=(t>=lo)&(t<hi)
            rec['total']+=int(sl.sum())
            rec['changed']+=int(np.sum(a['closed'][sl]!=b['closed'][sl]))
            rec['before']+=int(np.sum(a['closed'][sl]!=target[sl]))
            rec['after']+=int(np.sum(b['closed'][sl]!=target[sl]))
        # Alter only the measured width trace supplied to the auxiliary
        # contact model. No claims of closed-loop recovery from this probe.
        sel=np.flatnonzero((pack['ix']>=m['hold']+5)&(pack['ix']<m['release']-5))
        if not len(sel): continue
        j=int(sel[0])
        sim={}
        for name,w in [('original',None),('narrow',9.),('empty',5.2),('reopening',np.linspace(5.1,17,8)),
                       ('settled',13.8)]:
            other=dict(pack,st=pack['st'].copy())
            if w is not None:other['st'][j,:,6]=w
            if name=='settled' and j>0:other['st'][j-1,:,6]=np.linspace(5.1,17,8)
            val=infer(net,other)[1][j]
            sim[name]=[round(float(p),4)for p in val]
        sims.append(dict(id=k,scores=sim))
    dump('segments.json',dict(phases=counts,probes=sims))
if __name__=='__main__':review()
