"""Matched-depth input substitutions on I2. Sensitivity only, no closed-loop claim."""
from common_steady import *
from ready_predictor import E15
from catalog import catalog
from functools import lru_cache
import cv2,torch
cv2.setNumThreads(1)
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.60)
@lru_cache(maxsize=160)
def im(p):
 a=cv2.imread(str(p))
 return np.stack(np.hsplit(cv2.cvtColor(a,cv2.COLOR_BGR2RGB),2))
def frame(b,q,j):
 row=q[j];w=row['window']
 x=np.stack([im(b.path.with_suffix('')/a['images']['model'])for a in w])
 seq=[tuple(r['cameras'][z]['sequence']for z in ('external','wrist'))for r in w]
 return x,np.array(row['plan']['state_rows']),row['history'],seq
@torch.inference_mode()
def replay():
 cfg=catalog()['I2-MLR-IFA-E15-Steady1440-A23-20261220']
 core=E15(cfg)
 ref=Trial(7); rb=ref.inputs()
 res=[]
 for i in [0,1,2,4]:
    b=Trial(i)
    ix=b.inputs()
    core.reset_history();core.clear_frames()
    k=load_at(b)
    if i<2:
        start=first_y(b,k,opened(b,k),170)
        stop=first_y(b,start,opened(b,k),100)
    else:start=k;stop=b.n
    result={}
    matches=[]
    for j in range(start,stop):
        p=b.x[j,1]
        m=140+int(np.abs(ref.x[140:211,1]-p).argmin())
        matches.append(abs(ref.x[m,1]-p))
        xa,sa,ts,seq=frame(b,ix,j)
        xb,sb,_,_=frame(ref,rb,m)
        masks={'actual':0,'wrist':2,'jaw':4,'axes':8,'all':15,'J1-3':16,'J4-6':32,'J5':64,'J4':128,'J6':256}
        for name,f in masks.items():
            x=xa.copy();z=sa.copy()
            if f&1:x[:,0]=xb[:,0]
            if f&2:x[:,1]=xb[:,1]
            if f&4:z[:,6]=sb[:,6]
            if f&8:z[:,:6]=sb[:,:6]
            if f&16:z[:,:3]=sb[:,:3]
            if f&32:z[:,3:6]=sb[:,3:6]
            if f&64:z[:,4]=sb[:,4]
            if f&128:z[:,3]=sb[:,3]
            if f&256:z[:,5]=sb[:,5]
            q=dict(q=z[-1].tolist(),state_rows=z.tolist(),mode_at_query='execute',execution=1)
            y=np.array(core.predict_window(x,q,ts,seq))[:6]
            if not f:assert np.max(abs(y-b.p[j,:6]))<1.e-5
            # Apply the predicted joint increment to the same local observed pose.
            delta=fk(sa[-1,:6]+(y-z[-1,:6]))[0]-fk(sa[-1,:6])[0]
            result.setdefault(name,[]).append(delta)
    def stats(x):
        a=np.array(x)
        return dict(mean=rnd(a.mean(0),3),down2=int((a[:,2]<-2).sum()),xplus=int((a[:,0]>0).sum()),pull=int((a[:,1]<0).sum()))
    res.append(dict(index=i,n=stop-start,first=int(start),stop=int(stop),matcherr=rnd(np.percentile(matches,[50,100])),masks={k:stats(x)for k,x in result.items()}))
 return res
if __name__=='__main__':show(replay())
