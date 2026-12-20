"""Sensitivity of the very first close to observed gap following the old close.
Keep RGB, time, and 6 joints. Counterfactuals with a held-open width are not physical rollouts.
"""
from staged_replay import *
from recode import Trunk
def replace_stream(b,hit,stop,tr,gap):
    x=b['x'][:stop].clone()
    f=b['stage'][:stop].clone()
    if gap is not None:
        for i in range(hit+1,stop,128):
            sl=slice(i,min(i+128,stop))
            q=arr(x[sl,-56:]).reshape(-1,8,7).copy()
            mask=arr(b['h'][sl])>int(b['send_ns'][hit])
            q[:,:,6]=np.where(mask,gap*.001,q[:,:,6])
            xx,ff=tr.rebuild(x[sl],f[sl],q,b['visual'][sl])
            x[sl]=xx;f[sl]=ff
    return dict(x=x,stage=f,t=b['t'][:stop])
def decode(r,m,f):
    x,a,t=go(f['x']),go(f['stage']),go(f['t'])
    d=m.step(x,a)
    z,_,g=r.walk(x[None],a[None],t[None],d[None])
    w=WIDTH[arr(z[0,1:,0]).astype(int)]
    mm=arr(g[0,:,0]-g[0,:,1:].amax(1)+d)
    y=np.flatnonzero(w==5)
    return dict(first=int(y[0])if len(y)else None,
           margin_max=float(mm.max()),at116=float(mm[116])if len(mm)>116 else None)
@torch.no_grad()
def run():
    seed();audit()
    tr=Trunk();r=Replay();m=selected()
    fixed=read(D/'fixed.json')['replay']
    rows=[]
    for i,old in enumerate(fixed):
        b=archive(i);end=old['actual']['first_close']
        if end is None:end=old['n']-1
        stop=min(old['n'],end+40)if i!=0 else old['n']
        vals={}
        for gap in [None,53.,54.,55.,56.,57.]:
            f=replace_stream(b,end,stop,tr,gap)
            z=decode(r,m,f)
            if gap is None:assert z['first']==old['new']['first_close']
            vals[str(gap)]=z
        print(i,stop,[v['first']for v in vals.values()],flush=True)
        rows.append(dict(window=old['window'],end=end,stop=stop,values=vals))
    save('open_sensitivity.json',rows)
    print('PASS')
if __name__=='__main__':run()
