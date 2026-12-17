"""Shared offline representation. World displacement and local relative orientation."""
from common import *
def landmarks(m):
    u=m['second'][-1];stop=m['stop']
    x=fk(state[u:stop,:6].astype(float))[0]
    peak=np.argmax(x[:,1]-np.minimum.accumulate(x[:,1]))
    slot=np.argmin(x[:peak+1,1])
    lift=np.argmax(x[:slot+1,2])
    assert 0<lift<slot<peak<len(x)
    return np.array([u,u+lift,u+slot,u+peak,stop])
def rgbview(v):
    # T x 2 x 3 x H x W. Keep the external drawer at its native resolution.
    top=v[:,0,:,4:84,40:136]
    wrist=v[:,1,:,0:144,0:192].reshape(len(v),3,72,2,96,2).mean((3,5),dtype=np.float32)
    return np.concatenate([top[:,:,:72],wrist.astype('uint8')],axis=1)
def memory(x):
    low=np.minimum.accumulate(x[:,1])
    high=np.maximum.accumulate(x[:,2])
    rise=np.maximum.accumulate(x[:,1]-low)
    return np.c_[low,high,rise]
def obs(q,x,h):
    # q and x are aligned [batch,8,*]. h holds running extrema from the open edge only.
    v=x[:,-1]
    return np.c_[q[:,-1,:6],v,h,(x[:,[0,3,5]]-v[:,None]).reshape(len(q),-1),
                 (q[:,[0,4],:6]-q[:,-1:,:6]).reshape(len(q),-1),q[:,[0,4,7],6]]
def relative(x,r,target):
    u,v=fk(target.astype(float))
    return np.concatenate([(u-x[:,None])/40.,R.from_matrix((r[:,None].swapaxes(-2,-1)@v).reshape(-1,3,3)).as_rotvec().reshape(u.shape)/.18],-1)
def prepare(split):
    out=[]
    for m in marks:
        if m['split']!=split:continue
        ids=indices(m);a,l,j,k,b=landmarks(m)
        base=a-7
        im=rgbview(images[base:b])
        q=state[base:b].astype(float)
        x,r=fk(q[:,:6])
        u=ids-base
        hist=u[:,None]+np.arange(-7,1)
        f=obs(q[hist],x[hist],memory(x[7:])[ids-a])
        y0=relative(x[u],r[u],command[ids[:,None]+np.arange(8),:6])
        y1=relative(x[u],r[u],state[ids[:,None]+np.arange(1,9),:6])
        # Alignment, outside approach, forward stroke and return. Future
        # landmarks are only labels, never used to form input features.
        ph=np.searchsorted([l,j,k],ids,side='right')
        dest=np.choose(ph,[l,j,k,b-1])
        goal=(x[dest-base]-x[u])/130.
        # Proxy based on observed forward progress in successful demos.
        prog=np.clip((x[u,1]-x[j-base,1])/(x[k-base,1]-x[j-base,1]),0,1)
        prog=np.where(ids<j,0,np.where(ids>=k,1,prog))
        out.append(dict(im=im[u[:,None]+[-7,-3,0]],obs=f,cmd=y0,meas=y1,phase=ph,goal=goal,
            progress=prog,ix=ids,rank=np.full(len(ids),m['rank']),q=q[u,:6],landmark=np.tile([a,l,j,k,b],(len(ids),1))))
    return {key:np.concatenate([p[key]for p in out])for key in out[0]}
if __name__=='__main__':
    proof=rd(D/'preflight.json')
    for k,sp in enumerate(splits):
        batch=prepare(sp)
        assert digest(batch['ix'].tolist())==proof['index_sha'][k]
        assert all(np.isfinite(x).all() for x in batch.values())
        np.savez(D/(sp+'.npz'),**batch)
        print(sp,batch['im'].shape,np.bincount(batch['phase']),flush=True)
        del batch
