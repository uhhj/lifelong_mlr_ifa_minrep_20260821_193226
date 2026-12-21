"""Two small residual heads. Fit on the original I2 train split plus perturbed off-path observations only."""
from field import *
from front41 import first,pose
from jointview_predictor import wrist
from torch import nn
def handle_in(p,vis,delta):
 return np.c_[(p-[205,211,23,72,-12,15])/[32,33,22,22,16,20],
      (vis[:,:3]-[114,66,111])/[16,14,16],(vis[:,4]-.7)/.2,delta/18].astype('f')
def cube_in(feat,w,h,xy,proposed):
 return np.c_[(feat[:,:4]-[109,118,40,38])/[26,20,24,25],(feat[:,4]-950)/700,
     feat[:,5],(w-37)/15,(h-14)/23,(xy-[231,-34])/[38,38],proposed].astype('f')
def examples(split,seed):
 rng=np.random.default_rng(seed)
 a,v,x=first(split)
 assert len(a['edges'])=={'train':50,'val':8,'test':8}[split]
 near=(a['c']>=-15)&(a['c']<=1)&a['mask']
 ii=np.flatnonzero(near)
 n=len(ii)*24
 i=rng.choice(ii,n)
 anchor=np.stack([np.median(x[(a['e']==j)&(abs(a['c'])<=3)&a['mask'],:6],0)for j in range(len(a['edges']))])[a['e'][i]]
 delta=rng.normal(size=(n,2))*[15,8]
 err=rng.normal(size=(n,6))*[18,23,10,11,8,10]
 err[:n//3]*=.16
 actual=x[i,:6]+err
 optic=v[i].copy()
 optic[:,:3]+=err@c.data('projection')['A']+delta[:,[0,1,0]]+rng.normal(size=(n,3))*[2,3,2]
 # Mix optical extrinsic shifts and genuine displacement; neither has a unique inverse from one view.
 gap=anchor-actual
 goal=gap/(10+np.linalg.norm(gap[:,:3],axis=1,keepdims=True)*.45)
 goal[:,2]+= .8*(1-np.exp(-np.sum((gap[:,:2]/19)**2,axis=1)))
 label=np.exp(-.5*np.sum((gap/[8,9,8,14,16,14])**2,1))
 hx=handle_in(actual,optic,delta)
 hy=np.c_[goal,label].astype('f')
 im=np.load(c.C/'images.npy',mmap_mode='r')
 j=a['j']-a['edges'][a['e'],2]
 use=np.flatnonzero(a['mask']&(a['r']>=0)&(a['j']<=a['edges'][a['e'],3]))
 vis=np.array([wrist(im[a['j'][l],1].transpose(1,2,0))[:6]for l in use])
 k=rng.integers(len(use),size=5*len(use));i=use[k]
 vi=vis[k].copy()
 width=a['h'][i,-1,6]*1000
 height=x[i,2].copy()
 # Simulated empty grasp: missing or displaced cube beyond the fingers near the pickup plane.
 miss=rng.random(len(i))<.40
 width[miss]=rng.choice([30,55],sum(miss))+rng.normal(size=sum(miss))*.8
 height[miss]=rng.uniform(-3,24,sum(miss))
 side=rng.choice([-1,1],size=len(i))*rng.uniform(24,64,len(i))
 vi[miss,0]+=side[miss];vi[miss,1]-=rng.uniform(-6,50,sum(miss))
 vi[miss,2:5]*=rng.uniform(.05,.55,(sum(miss),1))
 vi[miss&(rng.random(len(i))<.65)]=[106,117,0,0,0,0]
 xy=x[i,:2].copy();xy[miss]=rng.normal([233,-32],[18,19],size=(miss.sum(),2))
 proposed=(j[i]>=0).astype(float);proposed[miss]=1.
 # Occlusion is normal in transit. During a real hold the cube can leave the crop entirely.
 normal=(~miss)&(rng.random(len(i))<.22)
 vi[normal]=[106,117,0,0,0,0]
 width[normal& (proposed==1)]=rng.normal(38,1.4,(normal&(proposed==1)).sum())
 # Include proposals without a close even at low altitudes.
 width[(proposed==0)&(~miss)]=rng.normal(55,1.1,((proposed==0)&(~miss)).sum())
 cx=cube_in(vi,width,height,xy,proposed)
 cy=np.c_[miss*1.6,miss.astype(float)].astype('f')
 return (hx,hy),(cx,cy)
def model(d,k):
 return nn.Sequential(nn.Linear(d,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),nn.Linear(48,k))
def loss(m,x,y):
 z=m(x)
 return (z[:,:-1]-y[:,:-1]).square().mean()+nn.functional.binary_cross_entropy_with_logits(z[:,-1],y[:,-1])
if __name__=='__main__':
 torch.manual_seed(714)
 tr=examples('train',41);val=examples('val',42)
 result={}
 for idx,tag in [(1,'cube2')]:
    x,y=map(torch.from_numpy,tr[idx]);v,b=map(torch.from_numpy,val[idx])
    net=model(x.shape[1],y.shape[1]);opt=torch.optim.AdamW(net.parameters(),lr=.003)
    curve=[];best=np.inf
    for epoch in range(1,31):
        for ii in torch.randperm(len(x)).split(384):
            opt.zero_grad(set_to_none=True);cost=loss(net,x[ii],y[ii]);cost.backward();opt.step()
        with torch.no_grad():
            error=float(loss(net,v,b));curve.append(error)
            if error<best:best=error;chosen=epoch;weights={k:t.clone()for k,t in net.state_dict().items()}
    net.load_state_dict(weights);net.eval()
    target=D/(tag+'.pt');assert not target.exists()
    torch.jit.script(net).save(str(target))
    result[tag]=dict(epoch=chosen,loss=best,initial=curve[0],n=len(x),val=len(v),sha=c.sha(target))
    print(tag,result[tag],flush=True)
 test=examples('test',43)
 for (x,y),tag in zip(test[1:],['cube2']):
    pred=torch.jit.load(str(D/(tag+'.pt')))(torch.from_numpy(x)).detach().numpy()
    result[tag]['synthetic_holdout']=dict(n=len(y),accuracy=float(np.mean((pred[:,-1]>0)==(y[:,-1]>.5))),motion_mae=np.abs(pred[:,:-1]-y[:,:-1]).mean(0))
 write('training2',result)
