"""Fit the camera displacement term on training secants, compose continuously with the existing Sync mix."""
from field import *
from front41 import first,pose
from jointview_predictor import decode
from eyes41 import points
def fit(sp):
    a,v,x=first(sp);use=(a['c']==0)&a['mask']
    dx=[];dy=[]
    for k in (2,5,8):
        j=np.arange(k,len(x));j=j[(a['c'][j]<=1)&(a['c'][j]>=-28)&(a['j'][j]-a['j'][j-k]==k)&a['mask'][j]&a['mask'][j-k]]
        dx.append(x[j,:6]-x[j-k,:6]);dy.append(v[j,:3]-v[j-k,:3])
    q=np.vstack(dx);y=np.vstack(dy);w=np.ones(len(q))
    for _ in range(12):
        jac=np.linalg.solve((q.T*w)@q+np.eye(6), (q.T*w)@y)
        w=(1.+np.mean((q@jac-y)**2,axis=1)/6.)**(-.5)
    return jac,np.median(v[use,:3],0)
class Servo:
    def __init__(self,jac,target):
        self.jac=jac;self.target=target
        metric=np.diag([.25,.25,.20,1.,1.,1.])
        self.reg=np.linalg.solve(jac.T@metric@jac+np.eye(3)*.045,jac.T@metric)
    def update(self,q,pred,weight,pt):
        p=pose(np.vstack((q,pred)))
        step=p[1]-p[0]
        err=self.target-pt[:3]
        desired=err/(10.+np.linalg.norm(err)*.55)
        d=(desired-step@self.jac)@self.reg
        adjusted=decode(q[None],(weight*d)[None])[0]
        return pred+(adjusted-q)
def replay(i,source,save=False):
    raw=np.load(D/(source+str(i)+'.npz'));b=trace(i)
    p=raw['p'].copy();xy=raw['cols'][:,0];cost=[]
    f=c.priv(i);rows=[r for r in map(json.loads,f.open())if r.get('sent')]
    for j in np.flatnonzero(xy):
        im=cv2.cvtColor(cv2.imread(str(f.with_suffix('')/rows[j]['images']['model'])),cv2.COLOR_BGR2RGB)
        pt=points(np.stack(np.hsplit(im,2)))
        start=time.perf_counter_ns()
        p[j,:6]=control.update(b['q'][j,:6],p[j,:6],xy[j],pt)
        cost.append((time.perf_counter_ns()-start)*1e-6)
    z,guard=dispatch(b,p,True)
    assert guard['ok'] and np.array_equal(p[:,6],raw['p'][:,6])
    delay=np.array(raw['ts'])
    delay[xy>0]+=np.array(cost)
    if save:
        assert not (D/('Visual%d.npz'%i)).exists()
        np.savez(D/('Visual%d.npz'%i),p=p,sent=z,ts=delay,cols=raw['cols'],aux=raw['aux'])
        write('Visual%d'%i,dict(hash=c.hasharray(p),n=len(p),extra_ms=sum(cost)/len(p)))
    tail=b['t']>b['t'][-1]-5
    for sp in ['train','val']:
        J,key=models[sp];start=pose(b['q'][tail,:6])
        end=pose(z[tail,:6])
        if not len(cost):continue
        offsets=[]
        for j in np.flatnonzero(tail):
            im=cv2.cvtColor(cv2.imread(str(f.with_suffix('')/rows[j]['images']['model'])),cv2.COLOR_BGR2RGB)
            offsets.append(key-points(np.stack(np.hsplit(im,2)))[:3])
        u=np.array(offsets);v=(end-start)@J
        wr=(v*u).sum(1)/np.linalg.norm(u,axis=1)
        gap=np.array([205.4,211.3])-start[:,:2];ds=end[:,:2]-start[:,:2]
        print(i,sp,'vis',round(np.median(wr),3),'xy',np.median((ds*gap).sum(1)/np.linalg.norm(gap,axis=1)).round(3),'z',np.median(end[:,2]-start[:,2]).round(3),'time',round(np.mean(cost),3))
if __name__=='__main__':
 models={k:fit(k) for k in ['train','val']}
 control=Servo(*models['train'])
 if 'probe'in sys.argv:
    for i in [5,6]:replay(i,'R')
 else:
    for i in range(1,8):replay(i,'Final',True)
