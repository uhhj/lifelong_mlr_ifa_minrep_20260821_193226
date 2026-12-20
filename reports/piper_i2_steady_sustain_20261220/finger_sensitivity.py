"""Open command sensitivity with real open image windows only.
A matched image is still a counterfactual, so only the first predicted close is scored.
No finger image is synthesized. No object coordinate is passed to the classifier.
"""
from motion_core import *
from candidate import pathway,ContextReplay,final
def alt(b,tr,other,sel,hit,style,gap):
    q=arr(b['x'][:,-56:]).reshape(-1,8,7).copy()
    changed=np.arange(len(q))>hit
    last=arr(b['send_ns'])[hit]
    mask=arr(b['h'])>last
    q[:,:,6]=np.where(mask,gap*.001,q[:,:,6])
    orig=b['x'].clone()
    stage=b['stage'].clone()
    v=b['visual'].clone().view(-1,8,2,512)
    if style!='none':
        f=other['visual'][sel].view(-1,8,2,512)
        if style in ['wrist','both']:
            v[changed,:,1]=f[changed,:,1]
            orig[changed,:1536]=other['x'][sel[changed],:1536]
            stage[changed,26:]=other['stage'][sel[changed],26:]
        if style in ['overhead','both']:
            v[changed,:,0]=f[changed,:,0]
        vis=v.flatten(2)
        orig[changed,2054:3078]=vis[changed,-1]
        orig[changed,3078:4102]=vis[changed,-1]-vis[changed,:3].mean(1)
    v=v.flatten(2)
    for j in range(hit+1,len(q),128):
        p=slice(j,j+128)
        orig[p],stage[p]=tr.rebuild(orig[p],stage[p],q[p],v[p])
    return dict(x=orig,stage=stage,t=b['t'])
@torch.no_grad()
def run():
    seed();audit()
    b=archive(0);hit=106
    ref=pos(arr(b['q'][:,:6]));idx=np.arange(len(ref))
    tr=Trunk();r=ContextReplay();m=final()
    rows=[]
    for a,j in [(0,106),(2,120),(7,126)]:
        d=archive(a)
        p=pos(arr(d['q'][:j,:6]))
        assert np.min(arr(d['q'][:j,6])[-12:])>51
        sel=np.abs(ref[:,1:2]-p[None,:,1]).argmin(1)
        gap=abs(ref[:,1]-p[sel,1])
        for swap in (['none']if a==0 else [])+['wrist','both']:
            cases=[]
            for width in [53.,55.,57.]:
                shifted=alt(b,tr,d,sel,hit,swap,width)
                z=pathway(r,m,shifted)
                events=changes(z['w'])
                first=events[1][0]if len(events)>1 else None
                cases.append(dict(gap=width,first=first,y=None if first is None else round(float(ref[first,1]),2),
                   maximum=round(float(np.max(z['margin'][hit+1:])),4)))
            print(a,swap,[s['first']for s in cases],flush=True)
            rows.append(dict(reference=a,stream=swap,n=len(ref)-hit-1,unique=int(len(np.unique(sel[hit+1:]))),
               max_y_error=round(float(gap[hit+1:].max()),3),results=cases))
    save('finger_sensitivity.json',rows)
    print('PASS')
if __name__=='__main__':run()
