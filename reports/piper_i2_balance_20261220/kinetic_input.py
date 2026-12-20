"""Four continuous velocity descriptors in the unused training basis directions."""
from strong import embed as position,POSE
from pose_input import geometry,load_reference,fk,np,torch
KIN={'speed4':('arm12',4.5),'speed7':('arm12',7.5),'speed10':('arm12',10.),
     'joint5':('arm16',5.5),'joint9':('arm16',9.),'space6':('blend16',6.)}
def raw(h):
    x=fk(h[:,[2,5,6,7],:6].reshape(-1,6))[0][:,1].reshape(-1,4)
    one=x[:,3]-x[:,2];two=.5*(x[:,3]-x[:,1]);long=.2*(x[:,3]-x[:,0])
    current=.34*one+.66*two
    return np.c_[one,two,long,current-long]
def embed(z,q,mode,meta=None):
    if mode not in KIN:return position(z,q,mode,meta)
    m,v=KIN[mode]
    ref=meta or load_reference()
    h=q.detach().cpu().numpy()if isinstance(q,torch.Tensor)else q
    h=h.astype(float)
    x=geometry(h,ref['constants'],POSE[m])
    info=raw(h)
    width=h[:,-1:,6]*1.e3
    u=np.exp(-.5*((width-ref['constants']['low'])/1.32)**2)
    extra=u*v*np.tanh(info/[2.65,2.2,2.2,1.3])
    both=np.c_[x,extra]
    mat=ref['matrix'].numpy()
    assert both.shape[1]==len(mat)
    return z+torch.as_tensor(both@mat,device=z.device,dtype=z.dtype)
