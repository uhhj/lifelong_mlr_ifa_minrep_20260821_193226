"""Reloaded model checks at paired context offsets, excluding real issues as training inputs."""
from verify_export import Restored
from phase_run import *
@torch.inference_mode()
def offsets(sp,m):
    b=frozen(sp);data=examples(sp)
    out={}
    for kind in [1,2,4]:
        mask=data['type']==kind
        ids=data['id'][mask];g=data['geo'][mask].float()
        x,f,t,mem=(b[k][ids]for k in ['x','f','t','before'])
        delta=(g[:,:3]-data['geo_all'][ids,:3])*torch.tensor([22.,26.,17.])
        mv=torch.stack([torch.ones(len(g)),torch.zeros(len(g)),torch.zeros(len(g))],1)
        st,su=(arr(b[k][ids])for k in ['steady','sustain'])
        state,route,raw,fl,p,v,w=m(*map(to,(x,f,t,mem,mv,g)))
        q=arr(x[:,-7:-1]).astype(float)
        step=joint(np.ones(len(g),bool),arr(p),arr(v),arr(x),st,su)
        xyz=pos(step)-pos(q);orig=pos(su)-pos(q)
        truth=arr(data['y'][mask])
        if kind==4:
            assert torch.equal(ids[::2],ids[1::2])
            pair=xyz[:,1].reshape(-1,2);change=pair[:,0]-pair[:,1]
            out['wrist_centroid']=dict(pairs=len(pair),positive=int((change>.08).sum()),
             median=float(np.median(change)),range=np.percentile(change,[10,90]))
        else:
            dim=kind-1;offset=arr(delta[:,dim])
            for label,sel in ([('X+',offset>5.),('X-',offset< -5.)]if not dim else [('Y-',offset< -5.)]):
                need=truth[:,dim]
                out[label]=dict(n=int(sel.sum()),closer=int((abs(xyz[sel,dim]+offset[sel])<abs(offset[sel])).sum()),
                  mean_step=float(xyz[sel,dim].mean()),p90_abs=float(np.percentile(abs(xyz[sel,dim]),90)),
                  still_open=int((arr(state[:,0])[sel]==2.).sum()))
    return out
def run():
    seed();m=Restored().eval();q={}
    for sp in ['val','test']:
        q[sp]=offsets(sp,m);log(sp,q[sp])
    save('paired_offsets.json',q)
    log('PASS')
if __name__=='__main__':run()
