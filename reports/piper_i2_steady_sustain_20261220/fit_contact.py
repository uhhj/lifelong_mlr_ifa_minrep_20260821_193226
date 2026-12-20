"""Validation-only checkpoint competition. No real trial enters the loader, updates or ranking."""
from common_stage import *
from jaw_replay import Demonstrations,Replay,go,arr
from contact_head import Contact,vector
from challenges import summary,NAMES
SETTINGS=dict(seed=1816,epochs=30,steps=81,batch=256,lr=.001,wd=.01,lr_min=.00002,
    inherited='A23 epoch 13',targets=[5,30,55],groups=dict(original=128,synthetic=128))
def probe(sp):
    p=D/(sp+'_probe.pt')
    info=read(D/(sp+'_probe.json'))
    assert info['private_sha']==sha(p)and info['split']==sp
    r=load(p)
    assert torch.isfinite(r['x']).all()
    return r
def margin(logits):return logits[:,0]-logits[:,1:].amax(1)
class Training:
    def __init__(self,b):
        assert b['sp']=='train' and b['desc']==read(D/'index.json')['data']['train']
        path=D/'train_context.pt'
        assert sha(path)==read(D/'train_context.json')['hash']
        c=load(path);p=probe('train')
        # No labels, sequence positions, timestamps or handover flags are inputs.
        a=vector(b['x'][0],b['stage'][0])
        self.X=go(torch.cat([a,vector(p['x'],p['stage'])]))
        self.z=go(torch.cat([c['logits'],p['raw']]))
        self.kind=go(torch.cat([torch.full((len(a),),-1),p['kind']]))
        self.n=len(a)
        valid=b['valid'];edge=b['aux']==0
        hist=c['state'][:,0].numpy()
        self.match=go(np.r_[((b['y']==0)&(hist==2)),p['kind'].numpy()>=5]).long()
        self.appr=go(np.r_[edge|((b['aux']==1)&(hist==2)),np.ones(len(p['kind']),bool)])
        self.norm=self.X[:len(a)][go(valid)]
        assert self.norm.shape[0]==20711 and self.z.shape[1]==3
        self.parts=[]
        def group(ok,n):
            ids=go(np.flatnonzero(ok&valid));assert len(ids)
            self.parts.append((ids,n))
        group(np.ones_like(valid),48)
        group((b['aux']==0)&(hist==2),20)
        group((b['aux']==1)&(hist==2),20)
        group((b['aux']>=2)&(np.abs(margin(c['logits']).numpy())<3.5),40)
        kind=p['kind'].numpy()
        for t,n in enumerate([8,20,24,24,16,20,16]):
            ix=go(np.flatnonzero(kind==t))+len(a)
            if t<5:
                hard=ix[margin(self.z[ix])>-1.8]
                if len(hard):
                    self.parts.append((hard,n//2));n-=n//2
            self.parts.append((ix,n))
        assert sum(k for _,k in self.parts)==SETTINGS['batch']
    def batches(self,steps):
        return torch.cat([ids[torch.randint(len(ids),(steps,n),device='cuda')]for ids,n in self.parts],1)
    def loss(self,m,i,style):
        x=self.X[i];k=self.kind[i];y=self.match[i];orig=self.z[i]
        dx,aux=m(x)
        true_margin=margin(orig)
        a=dx+true_margin
        pos=y.float();sign=pos*2-1
        # Teach hard negatives, but also retain a healthy ability to request CLOSE
        # at a real grasp and under slightly displaced proprioception.
        hard=F.softplus((1.65-sign*a)*1.35)/1.35
        visual=F.cross_entropy(aux,y,reduction='none')
        distill=(dx.square()*.28+(torch.sigmoid(a)-torch.sigmoid(true_margin)).square()*4.)
        clean=distill*(1.+2.*(~self.appr[i]).float())
        normal=.3*F.softplus(-sign*a)*self.appr[i].float()
        w,vis,retain,apart={'joint':(1.,.25,1.,.05),'focus':(1.35,.55,1.7,.16),'visual':(1.2,1.,1.4,.07)}[style]
        if style=='visual':
            # Paired view ablation inside training, both modalities remain in inference.
            mixed=x.clone()
            mixed[:,0:43]=torch.where(torch.rand((len(i),1),device='cuda')<.42,
                                    m.mu[None,:43],x[:,:43])
            dx2,_=m(mixed)
            hard=hard+.35*F.softplus(1.1-sign*(true_margin+dx2))
        # Continuous extra separation on low/shallow held poses without a deployment rule.
        sep=(~y.bool()).float()*F.softplus(dx+2.)
        synthetic=w*hard+vis*visual+apart*sep+.002*dx.square()
        natural=retain*clean+normal
        value=torch.where(k>=0,synthetic,natural)
        return value.mean(),torch.stack([value[:128].mean(),value[128:].mean(),dx.abs().mean()]).detach()
def score(d,m):
    r=np.array([m[k]['close']/m[k]['n']for k in NAMES])
    cost=10*(8-d['full'])+4*(8-d['first12'])+5*d['early']+.12*d['early_all']
    cost+=.25*max(0,67-d['kept'])+.1*max(0,36-d['event_hits'])+.08*abs(d['actual_events']-40)
    cost+=.004*max(0,d['errors']-153)
    cost+=np.dot([1.,3.,5.,2.,2.,2.,1.5],np.r_[r[:5],1-r[5:]])
    return round(float(cost),7)
class Validation:
    def __init__(self):
        b=demo('val')
        self.demo=Demonstrations(b)
        self.r=Replay()
        fresh=self.demo.run(self.r)
        assert fresh==read(D/'a23_reference.json')['val']
        self.X=go(torch.stack([vector(x,f)for x,f in zip(b['x'],b['stage'])]))
        v=probe('val')
        self.synth=go(vector(v['x'],v['stage']))
        self.raw=go(v['raw'])
        self.kind=v['kind'].numpy()
    @torch.no_grad()
    def assess(self,m):
        m.eval()
        change=lambda x:torch.cat([m(q)[0]for q in x.split(512)])
        natural=change(self.X.flatten(0,1)).view(*self.X.shape[:2])
        v=self.demo.run(self.r,natural)
        c=summary(self.raw,self.kind,change(self.synth))
        return dict(val=v,probes=c,cost=score(v,c),mean_abs=float(natural[0].abs().mean()))
def train(tag,smoke=False):
    cfg=SETTINGS
    seed(cfg['seed']);meta=audit()
    assert (D/'index.json').exists()
    stamp=time.time()
    data=Training(demo('train'))
    v=Validation()
    m=Contact(data.X.shape[1]).cuda()
    m.moments(data.norm)
    start=v.assess(m)
    assert start['val']==read(D/'a23_reference.json')['val'] and start['mean_abs']==0
    print('begin',tag,'cost',start['cost'],'n_parameters',sum(p.numel() for p in m.parameters()),flush=True)
    optim=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(optim,T_max=cfg['steps']*cfg['epochs'],eta_min=cfg['lr_min'])
    best=None
    history=[]
    count=0
    for epoch in range(1,(1 if smoke else cfg['epochs'])+1):
        m.train()
        stats=[]
        for i in data.batches(4 if smoke else cfg['steps']).unbind():
            optim.zero_grad(set_to_none=True)
            loss,info=data.loss(m,i,tag)
            loss.backward()
            norm=nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True)
            optim.step();sched.step()
            stats.append(torch.cat([loss.detach().view(1),info,norm.view(1)]));count+=1
        measured=v.assess(m)
        row=dict(epoch=epoch,steps=count,loss=torch.stack(stats).mean(0).tolist(),**measured)
        history.append(row)
        print(tag,epoch,count,np.round(row['loss'][0],5),row['cost'],row['val']['first12'],row['val']['full'],
              row['val']['kept'],[a['close']for a in row['probes'].values()],round(time.time()-stamp,2),flush=True)
        if best is None or row['cost']<best['cost']:
            best=row
            if not smoke:
                params={k:t.cpu()for k,t in m.state_dict().items()}
                h=pack(tag+'_best.pt',dict(params=params,dim=data.X.shape[1],parent=sha(A23),epoch=epoch,steps=count,tag=tag))
        if not smoke:save(tag+'_history.json',history)
    if smoke:
        assert count==4 and row['mean_abs']>0 and np.isfinite(row['loss']).all()
        save('smoke.json',dict(reference=start,smoke=row,params=sum(p.numel()for p in m.parameters())))
    else:
        assert count==2430 and np.isfinite([row['loss']for row in history]).all()
        done=dict(config=cfg,tag=tag,updates=count,elapsed=round(time.time()-stamp,2),
            peak_mib=torch.cuda.max_memory_reserved()/2**20,best=best,sha=h,reference=start,
            audit=meta,code={k:sha(D/k)for k in ('common_stage.py','recode.py','challenges.py','contact_head.py','fit_contact.py','jaw_replay.py')})
        assert audit()==meta
        save(tag+'_done.json',done)
    print('PASS',tag,flush=True)
if __name__=='__main__':
    train(sys.argv[1],'--smoke'in sys.argv)
