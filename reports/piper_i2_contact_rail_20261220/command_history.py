"""Train on different command histories in displaced poses. Archive-only preparation."""
import train_local as tl
from train_local import tw,tr,ta,Chart
from objective import *
from local_axes import *
class Histories(tl.LocalData):
    def __init__(self,sp,base):
        tw.Wide.__init__(self,sp,base)
        self.change=None
        self.matrix={}
        self.report={}
        j=jacobian(self.q)[:,:3]
        for method in ('local',):
            r=rotation(j,method)
            self.report[method]=evidence(j,method)
            self.matrix[method]=gpu(r.transpose(0,2,1)*U[None,:6,None]/U[None,None,:6]).float()
        if sp=='train':self.more()
    def more(self):
        # Map time-aligned feedback and command residuals from a training
        # sequence to a second arm posture, matching the local differential.
        # Future commands in the differentiable rollout come only from the GMM.
        n=self.true_n
        rng=np.random.default_rng(68314)
        ids=np.flatnonzero(self.pairs&(numpy(self.b['variant'])>=10))
        old=numpy(self.h_seq)[:n,0]
        y=self.loc[ids,1]
        pool=np.argsort(self.loc[old,1])
        k=np.searchsorted(self.loc[old[pool],1],y)
        src=pool[(k+rng.integers(-72,73,len(k))).clip(0,n-1)]
        J=jacobian(self.q[ids])*np.array([1,1,1,82,82,82])[None,:,None]
        K=jacobian(self.q[old[src]])*np.array([1,1,1,82,82,82])[None,:,None]
        JT=J.transpose(0,2,1)
        A=np.linalg.solve(JT@J+np.eye(6)*15**2,JT@K)
        orig=numpy(self.h_free)[src]
        f=np.einsum('bij,btkj->btki',A,orig)
        start=self.q[ids]-f[:,0,0]
        limit=numpy(self.h_limits)
        valid=((start>=limit[:,0])&(start<=limit[:,1])).all(1)
        ids=ids[valid];src=src[valid];f=f[valid];start=start[valid]
        self.base_n=self.total_n
        self.total_n+=len(src)
        assert len(src)>2000 and abs(start+f[:,0,0]-self.q[ids]).max()<1.e-9
        self.h_seq=torch.cat([self.h_seq,gpu(ids[:,None].repeat(6,1))])
        self.h_zero=torch.cat([self.h_zero,gpu(start).float()])
        self.h_free=torch.cat([self.h_free,gpu(f).float()])
        self.h_obs=torch.cat([self.h_obs,self.h_obs[src]])
        self.h_step=torch.cat([self.h_step,self.h_step[src]])
        self.from_lag=dict(n=len(ids),examples=hash_arr(torch.as_tensor(ids)),source=hash_arr(torch.as_tensor(src)),history=hash_arr(torch.as_tensor(f)))
    def h_draws(self,steps):
        g=torch.Generator().manual_seed(16486)
        pairs=[(0,self.true_n,32),(self.true_n,self.base_n,20),(self.base_n,self.total_n,44)]
        out=torch.cat([torch.randint(a,b,(steps,n),generator=g) for a,b,n in pairs],1)
        return out.to(GPU)
    def draws(self,steps):
        batches=super().draws(steps)
        self.schedule.update(projected=self.from_lag)
        return batches
def lagloss(head,b,ids,times,cfg):
    gain,wz,dc=cfg[7:]
    base,terms=tl.preserve(head,b,ids,times,cfg[:7])
    # Average tail cost under different camera and send-time lags. The
    # coefficient on downward error is varied as a training ablation only.
    pred,_=b.h_predict(head,times)
    def robust(p,span):
        x,y,z=p.unbind(1)
        ax=h(x*1.15)+.09*x.square()
        up=h(z*1.55)+.22*z.square()+dc*h(F.relu(-z)*1.75)
        return .71*ax+wz*up+.45*h(F.relu(y+span))
    out=(robust(pred[:,1],10.)+.55*robust(pred[:,0],4.)+.28*robust(pred[:,2],11.)).mean()
    total=base+gain*out
    return total,torch.cat([total.detach()[None],terms[1:],out.detach()[None]])
def prepare():
    tl.prepare()
    tr.FAMILY='history'
    tr.PLANS={k:dict(mode=m,lr=.000048,layers=3,loss=[2.,2.,.86,5.9,.93,.42,1.52,*cfg])for k,m,cfg in [
       ('trail','local',[.68,.82,.0]),('lag','local',[1.46,1.,.31]),
       ('equal','local',[1.26,1.07,.77]),('follow','local',[2.13,1.2,.14])]}
    deps=tr.dependencies
    tr.dependencies=lambda:dict(deps(),**{'command_history.py':sha(Path(__file__))})
    tr.Bank=Histories
    tr.compute=lagloss
    tr.fit.__defaults__=(lagloss,)
if __name__=='__main__':
    prepare()
    if sys.argv[1]=='smoke':tr.smoke()
    else:
        assert sys.argv[1]=='fit'
        tr.run()
