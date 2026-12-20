"""Start a counterfactual window with the complete incoming causal memory."""
from phase_run import *
@torch.inference_mode()
def restored(model,b,geo,initial=None):
    ep=arr(b['ep']);k=np.unique(ep)
    assert np.array_equal(k,np.arange(len(k)))
    n=[np.flatnonzero(ep==i)for i in k]
    tab=to(np.stack([np.pad(j,(0,max(map(len,n))-len(j)),mode='edge')for j in n]))
    row=to(torch.cat([b['x'],b['f'],b['t'][:,None],as_tensor(geo)],1))
    extra=getattr(model,'extra',0);hist=blank(len(n));flags=torch.zeros(len(n),2+extra,device='cuda');tmp=row[tab[:,0]]
    if initial is not None:
        hist.copy_(initial[0]);flags.copy_(initial[1])
    with torch.jit.optimized_execution(False):
        g,d=cgraph(lambda:model(tmp[:,:4158],tmp[:,4158:4307],tmp[:,4307],hist,flags,tmp[:,4308:]))
        out=[]
        for j in tab.T:
            tmp.copy_(row[j]);g.replay()
            s,r,l,new,p,v,w=d
            out.append(torch.cat([hist,flags[:,:2],s[:,:1],r[:,None].float(),l,new[:,:2],p,v.flatten(1),w[:,None],flags[:,2:]],1))
            hist.copy_(s);flags.copy_(new)
    z=torch.stack(out,1).cpu()
    v=torch.cat([y[:len(i)]for y,i in zip(z,n)])
    assert torch.isfinite(v).all() and v.shape[1]==97+extra,v.shape
    return dict(before=v[:,:52],flags=torch.cat([v[:,52:54],v[:,97:]],1),code=v[:,54].long(),route=v[:,55].long(),raw=v[:,56:59],
        active=v[:,59].bool(),prob=v[:,61:66],delta=v[:,66:96].view(-1,5,6),weight=v[:,96])
