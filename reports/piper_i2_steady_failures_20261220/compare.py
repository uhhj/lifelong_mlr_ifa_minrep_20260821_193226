"""Re-evaluate frozen E15 and Steady on identical real states and images, offline only."""
from common_steady import *
import cv2, torch, copy
from catalog import catalog,WORK
from ready_predictor import I2Ready
from functools import lru_cache
cv2.setNumThreads(1)
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.65)
new='I2-MLR-IFA-E15-Steady1440-A23-20261220'
old='I2-MLR-IFA-E15-A23-20261218'
def measure(b,p,lo,hi):
    a=p[lo:hi]-b.x[lo:hi]
    return dict(n=len(a),dx_y_z=rnd(a.mean(0),3),down2=int((a[:,2]<-2).sum()),up5=int((a[:,2]>5).sum()),
                out=int((a[:,1]<0).sum()),right=int((a[:,0]>0).sum()))
@lru_cache(maxsize=40)
def pic(p):
    z=cv2.imread(str(p))
    return np.stack(np.hsplit(cv2.cvtColor(z,cv2.COLOR_BGR2RGB),2))
@torch.inference_mode()
def run():
    cfg=catalog()
    p=cfg[new]
    assert p['jaw_step']==cfg[old]['jaw_step']
    a,h=[torch.load(WORK/cfg[t]['checkpoint'],weights_only=True,mmap=True,map_location='cpu') for t in (old,new)]
    assert all(torch.equal(v,h['decoder'][k])for k,v in a['decoder'].items()if not k.startswith('policy_head.'))
    model=I2Ready(p)
    steady=model.core.net.policy_head.head
    parent=copy.deepcopy(steady)
    parent.load_state_dict({k[12:]:v for k,v in a['decoder'].items() if k.startswith('policy_head.')})
    result=[]
    for i in range(5):
        b=Trial(i)
        inputs=b.inputs()
        assert cfg[new]==b.header['policy']
        model.reset_history()
        vecs=[];prior=[];check=[];ph=[];comp=[]
        for row in inputs:
            w=row['window']
            im=np.stack([pic(b.path.with_suffix('')/x['images']['model'])for x in w])
            q=dict(q=row['q'],state_rows=row['plan']['state_rows'],execution=1,mode_at_query='execute')
            seq=[tuple(x['cameras'][z]['sequence']for z in ('external','wrist'))for x in w]
            output=model.predict_window(im,q,row['history'],seq)
            vecs.append(output)
            ph.append(model.trace['m6_stage'])
            x=model.core.latent.expand(10,-1).contiguous()
            comp.append(model.trace['component'])
            for group,net in [(prior,parent),(check,steady)]:
                mu,_,l=net.forward_fn(x)
                pred=mu[0,l[0].argmax(),:6].cpu().numpy()
                group.append(np.array(row['plan']['state_rows'][-1],float)[:6]+pred*model.core.units[:6])
        parity=float(np.abs(np.asarray(vecs)-b.p).max())
        delta=float(np.abs(np.asarray(check)-b.p[:,:6]).max())
        assert np.array_equal(np.asarray(ph),b.phase)
        assert parity<1e-5 and delta<1e-5,(parity,delta)
        base=fk(np.asarray(prior))[0]
        contact=int(np.flatnonzero((b.u[:,6]==5)&(b.amps<-800)&(b.q[:,6]<16))[0])
        end=next((j for j in range(contact+1,b.n) if b.u[j,6]==55),b.n)
        k=next((j for j in range(contact,end) if b.x[j,1]<170),end)
        exceed=next((j for j in range(contact,end) if b.x[j,1]<100),end)
        segs={'initial':[0,b.c],'approach':[b.depth(130),b.c],'held':[contact,end],
              'middle':[k,exceed],'after_open':[end,b.n]}
        parts={key:{k:measure(b,v,start,stop)for k,v in [('E15',base),('steady',b.pred),('sent',b.sent)]}
          for key,(start,stop)in segs.items()if stop>start}
        result.append(dict(n=b.n,maximum_error=parity,head_error=delta,phases_equal=True,intervals=segs,parts=parts))
    return result
if __name__=='__main__':show(run())
