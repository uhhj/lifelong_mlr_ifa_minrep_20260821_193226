"""Frozen A0 front end with causal learned post-handoff residuals. No hardware backend."""
from train_heads import *
import runner,i2_aligned_a0 as mod
from scipy.special import softmax,expit
torch.cuda.set_per_process_memory_fraction(.22)
torch.set_num_threads(2)

def features(src,st,uv,hist):
    x=fk(st[-1,:6].astype(float))[0]
    v=x-fk(st[0,:6].astype(float))[0]
    prev=np.asarray(hist,float)
    rolling=np.array([prev[-n:].sum()/n for n in [1,8,24,48]])
    xyz=feats(x[None],v[None],st[None],rolling[None],uv[None])
    return np.r_[xyz[0],wrist(src[-1,1])]

class Candidate:
    def __init__(self):
        self.norm=dict(np.load(root/'norm.npz'))
        self.head=network(len(self.norm['center']))
        self.head.load_state_dict(torch.load(root/'heads.pt',weights_only=True,map_location='cpu'))
        self.head.eval()
        self.reset()
    def reset(self):
        self.history=collections.deque(maxlen=48)
        self.uv=None
        self.tail=None

    def infer(self,src,q,st,row,fr,ba,params):
        if self.uv is None:
            uv=np.nanmedian([top(s[0])for s in src],axis=0)
            self.uv=np.where(np.isfinite(uv),uv,self.norm['uv'])
        goal=(design(self.uv[None])@self.norm['beta'])[0]
        v=features(src,st,goal,self.history)
        out=self.head(torch.tensor((v-self.norm['center'])/self.norm['scale'],dtype=torch.float32)).detach().numpy()
        prob=expit(out[:8])
        stage=softmax(out[8:17])
        x,r=fk(q[:6].astype(float))
        goalw=x[:2]+out[17:19]*35
        move=out[19:].reshape(8,3)*20
        rel,classes=mod.fuse(row,fr,ba)
        post=row['post']
        effort,correction,vote=params
        # Continuous mixture: the original J35 branch is unchanged.
        intent=((1-post)*fr[1]+post*ba[1])[:,1:3].sum(1)
        front=row['vote']*row['aux']+(1-row['vote'])*(.68*intent+.32*row['closed'])
        orig=(1-post)*front+post*(.92*intent+.08*row['closed'])
        reach=stage[3]+stage[4]
        miss=stage[8]
        # Release depends on recent intent as well as physical opening.
        releasing=stage[2]+stage[3]*(1-row['phase'][3])
        alpha=post*(.12+.26*reach+.22*releasing+.88*miss)
        corrected=orig+alpha*(prob-orig)
        # Fuse overlapping intent evidence softly at block boundaries.
        if self.tail is not None:
            strength=post*vote*np.exp(-np.arange(8)/1.6)*(stage[2]+stage[3])
            corrected=corrected+strength*(self.tail-corrected)
        self.tail=corrected[-1]
        pred=rel[:,:3]@r.T
        # Controller in the local observed task frame. XY attraction increases on descent;
        # height is still predicted from the demonstrations.
        goalmix=.65*goal+.35*goalw
        auxxy=goalmix-x[:2]
        shape=np.arange(1,9)[:,None]/8
        attraction=shape*.42*auxxy
        drop=1/(1+(x[2]/70)**2)
        approach=reach*(row['phase'][3]+row['phase'][4])/(1+((x[1]-goal[1])/76.)**4)
        part=pred+(move-pred)*(effort*approach+.92*miss)
        part[:,:2]+=correction*drop*approach*(attraction-part[:,:2])
        # Reapproach in the observed goal frame, continuously weighted by
        # estimated empty-grasp probability. Preserve the learned lift.
        retry=.32*shape*auxxy
        part[:,:2]+=miss*(retry-part[:,:2])
        rel[:,:3]=(pred+post*(part-pred))@r
        # Same two intent targets. No delayed output or additional action conditions.
        closed=np.stack([1-corrected,corrected],1).argmax(1).astype(bool)
        return rel,closed,dict(post=post,stage=stage,goal=goal,wrist_goal=goalw,prob=prob,score=corrected)

def stream(which):
    if which.startswith('r'):
        pack=dict(np.load(root/f'field{which[1:]}.npz'))
        for k,i in enumerate(pack['ids']):
            yield int(i),pack['stacks'][k],pack['q'][i].astype(np.float32),pack['st'][k],min(len(pack['t'])-int(i),8)
    else:
        last=-10
        for i in windows(marks[int(which)]):
            if i<last+8:continue
            yield int(i),images[i-7:i+1].copy(),state[i].copy(),state[i-7:i+1].copy(),8
            last=i

def keys(split):
    return [str(i)for i,m in enumerate(marks)if m['split']==split]
def decode(pair):
    return pair[0].cpu().numpy().astype(float),pair[1].cpu().numpy()
@torch.inference_mode()
def run(net,key,choices):
    net.reset_history()
    heads={n:Candidate() for n in choices}
    rows={n:[]for n in choices}
    for i,stack,q,st,n in stream(key):
        front=decode(net.branch(net,stack[None],st))
        row=net.memory.observe(stack,q,net.params)
        back_cache={}
        for name,config in choices.items():
            head=heads[name]
            past=tuple(head.history)
            if past not in back_cache:
                net.post.close_history.clear()
                net.post.close_history.extend(past)
                back_cache[past]=decode(net.branch(net.post,stack[None],st))
            back=back_cache[past]
            if name=='old':
                pose,jaw=mod.fuse(row,front,back)
                closed=np.isin(jaw,[1,2])
                info=dict(post=row['post'],stage=np.r_[row['phase'],0.])
            else:
                pose,closed,info=head.infer(stack,q,st,row,front,back,config)
            assert np.isfinite(pose).all()
            head.history.extend(closed[:n].tolist())
            rows[name].append(dict(ix=i,n=n,rel=pose,closed=closed,**info))
    for name,series in rows.items():
        result={k:np.array([u[k]for u in series])for k in series[0]}
        if key.startswith('r') and name=='old':
            t,q,p,a,h,ids=field_obs(int(key[1:])-1)
            assert np.array_equal(ids,result['ix'])
            pred=np.vstack([solve(q[i,:6].astype(np.float32),r)[:n] for i,r,n in zip(ids,result['rel'],result['n'])])
            assert np.max(abs(pred-p[:,:6]))<1e-5
            assert np.array_equal(np.where(result['closed'].ravel()[:len(t)],5,55),p[:,6])
        if not key.startswith('r') and name=='old':
            src=dict(np.load(base/(('a0_' if marks[int(key)]['split']=='val' else 'aligned_')+key+'.npz')))
            assert np.array_equal(src['ix'],result['ix'])
            assert np.array_equal(np.isin(src['jaw'],[1,2]),result['closed'])
        np.savez(root/f'{key}_{name}.npz',**result)
    print('verified',key,len(series),flush=True)

if __name__=='__main__':
    net=runner.load_policy(runner.PROFILES[profile])
    mode=sys.argv[2]
    if mode=='val':
        choices=dict(old=None,m1=[.24,.28,.53],m2=[.40,.44,.60],m3=[.53,.62,.65])
        save('grid.json',choices)
        targets=keys('val')
    else:
        choices=dict(old=None,candidate=rd(root/'selected.json')['params'])
        targets=['r2','r4','r3']+keys('test')
    for key in targets:run(net,key,choices)
    print('done')
