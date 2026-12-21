"""Independent wrist landmark audit. The drawer panel corner is not a policy feature.
Fit a local displacement map on the other trajectories, solely as an offline diagnostic."""
from project41 import *
import cv2
cv2.setNumThreads(1)
def gray(im):return cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
def peak(image,tpl):
    a=cv2.matchTemplate(gray(image)[:110,:116],tpl,cv2.TM_CCOEFF_NORMED)
    _,r,_,xy=cv2.minMaxLoc(a)
    return [xy[0]+17,xy[1]+10,r]
def geometry():
    tpl=gray(data('field1')['views'][109,1])[27:54,30:69]
    parts={}
    for i in [1,2,3,4,5,7,10]:
        b=trace(i)
        k=np.flatnonzero(b['raw'][:,6]==5)[0]
        t=b['t']
        idx=np.where((t>=t[k]-2.4)&(t<=t[k]))[0]
        v=data('field%d'%i)['views'][idx,1]
        f=np.array([peak(q,tpl)for q in v])
        p=pose(b['q'][idx])
        parts[i]=b,k,idx,f,p
    return parts
def jacobian(parts,exc):
    d=[];f=[];w=[]
    for i,(b,k,j,uv,p) in parts.items():
        if i==exc:continue
        for gap in [2,4,7]:
            d.append(p[gap:]-p[:-gap])
            f.append(uv[gap:,:2]-uv[:-gap,:2])
            w.append(np.minimum(uv[gap:,2],uv[:-gap,2])**4)
    d=np.vstack(d);f=np.vstack(f);w=np.concatenate(w)[:,None]
    wt=w.copy()
    for it in range(10):
        A=np.linalg.solve(d.T@(wt*d)+np.eye(6)*.3,d.T@(wt*f))
        wt=w/(1+np.sum((d@A-f)**2,1)[:,None]/6)
    return A
def panel(series):
    parts=geometry()
    mean=np.median(np.stack([parts[i][3][-1,:2] for i in [1,3,4,10]]),0)
    summary={}
    for i,(b,k,ix,f,p)in parts.items():
        mat=jacobian(parts,i)
        lab=f[4:,:2]-f[:-4,:2];proj=(p[4:]-p[:-4])@mat
        resid=np.linalg.norm(lab-proj,axis=1)
        row=dict(tip=f[-1,:2],confidence=f[-1,2],check_n=len(lab),check_positive=int(np.sum((lab*proj).sum(1)>0)),
             residual=np.median(resid),index=k)
        if i in (2,5,7):
            t=b['t'][ix];use=(t>t[-1]-1.);corner=f[use,:2];idx=ix[use]
            off=corner-mean
            row.update(n=len(idx),offset=np.median(off,axis=0),score=np.median(f[use,2]))
            for mode in ['original',series]:
                u=b['raw']if mode=='original'else data(mode+str(i))['pred']
                n,r=dispatch(b,u,True)
                assert r['ok']
                def count(a,q):
                    d=(pose(a[idx])-pose(q[idx]))@mat
                    g=np.linalg.norm(off,axis=1)-np.linalg.norm(off+d,axis=1)
                    return dict(positive=int((g>0).sum()),change=np.median(g),shift=np.median(d,axis=0),at=float(g[-1]))
                row[mode]=dict(model=count(u,b['q']),projected=count(n,b['meas']))
            emit(i,len(idx),row['original']['projected'],row[series]['projected'],'cross',row['check_positive'],row['check_n'],row['residual'])
        summary[str(i)]=row
    save(series+'_rim',dict(reference=mean,cases=summary))
if __name__=='__main__':
    panel(sys.argv[1])
    emit('COMPLETE')
