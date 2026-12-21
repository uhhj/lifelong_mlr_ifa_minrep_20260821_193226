"""C. Learned residuals inside the existing approach blend and JointView. No clock, record id or stop rule."""
from overlap import *
from guide2 import handle_in,cube_in,pose
from jointview_predictor import decode
class Assist:
 def __init__(self,m):
    self.m=m
    models={**c.read(D/'training.json'),**c.read(D/'training2.json')}
    for key in ('handle','block','cube2'):
        path=D/(key+'.pt')
        assert c.sha(path)==models[key]['sha']
        setattr(self,key,torch.jit.load(str(path),map_location='cpu').eval())
    self.mix=m.model.mix
    self.propose=self.mix.propose
    self.mix.propose=self.alignment
    self.pick=m.model.stream
    self.pick_step=self.pick.step
    self.pick.step=self.regrasp
 def reset_history(self):self.m.reset_history()
 @property
 def trace(self):return self.m.trace
 def alignment(self,h,b,axes,code,stage):
    a,go,part,w=self.propose(h,b,axes,code,stage)
    if w:
        q=h[:,-1,:6]
        z=self.handle(torch.from_numpy(handle_in(pose(q),b,self.mix.start)))[0]
        v=z[:-1].numpy()
        p=float(z[-1].sigmoid())
        correction=decode(q,v[None])[0]
        a=a+w*(correction-a)
        self.info[:2]=[float(w),p]
        # Categorical close/open proposal from the learned endpoint score.
        score=np.array([w*p,1-w*p])
        if np.argmax(score)==0:go=0;part=1
    return a,go,part,w
 def regrasp(self,x,tm,axes,prior,part,code,ct,h):
    post=self.pick.c.post
    a,go,stage,logits=self.pick_step(x,tm,axes,prior,part,code,ct,h)
    # This readout is trained for the pickup proposal. Other phases keep their original experts.
    if go!=1 or self.m.model.place.goal is not None:return a,go,stage,logits
    state=x[-7:].cpu().numpy()[None].astype(float)
    p=pose(state[:,:6]);width=state[:,6]*1000
    bx=cube_in(np.asarray(h)[None,:6],width,p[:,2],p[:,:2],np.array([float(go==1)]))
    z=self.cube2(torch.from_numpy(bx))[0]
    z1=self.block(torch.from_numpy(bx[:,:8].copy()))[0]
    probs=torch.stack([z1[1],z[1]]).sigmoid()
    prob=float(1.-(1.-probs).prod())
    lift_mm=float((probs@torch.stack([z1[0],z[0]]))/(probs.sum()+1.e-8))
    self.info[2:]=[prob,lift_mm,float(go)]
    # Blend the original step with the learned re-observation action.
    lift=decode(state[:,:6],np.array([[0.,0.,lift_mm,0.,0.,0.]]))[0]
    a=a+prob*(lift-a)
    vote=np.array([float(go==1)*(1.-prob),prob+float(go==2)*(1.-prob)])
    if vote.argmax()==1 and go==1:
        go=2;stage=part;self.pick.c.post=False
    return a,go,stage,logits
 @torch.inference_mode()
 def predict_window(self,*args):
    self.info=[0.]*5
    ans=self.m.predict_window(*args)
    self.m.trace['guide']=self.info
    return ans
if __name__=='__main__':
 init()
 m=Assist(make())
 for i in [4,5,6,3,1,2,7]:run(m,'Final',i)
