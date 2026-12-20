"""Paired offset curriculum. Split-specific data, no test or field calls in fit/selection."""
from fit_contact import SETTINGS,probe,margin,score
from context_contact import *
from jaw_replay import Demonstrations
from challenges import summary,NAMES
from paired_offsets import CLASSES
CONFIGS={
 'offset':(1.,1.,1.65,.05),
 'contrast':(1.2,1.3,2.4,.15),
 'retain':(2.8,1.1,2.2,.18)}
def pair(sp):
    fp=D/(sp+'_offset.pt')
    assert sha(fp)==read(D/(sp+'_offset.json'))['sha']
    return load(fp)
def jointdata(sp):
    a,b=probe(sp),pair(sp)
    return (torch.cat([vector(d['x'],d['stage'])for d in (a,b)]),
           torch.cat([a['raw'],b['raw']]),torch.cat([a['kind'],b['kind']+len(NAMES)]))
def grouped(raw,kind,delta):
    a=kind<len(NAMES)
    c=summary(raw[a],arr(kind[a]),delta[a])
    z=arr(margin(raw[~a])+delta[~a]);ident=arr(kind[~a])-len(NAMES)
    for j,k in enumerate(CLASSES):
        w=z[ident==j]
        c[k]=dict(n=len(w),close=int(sum(w>=0)),margin=np.percentile(w,[5,50,95,100]).round(3))
    return c
def rank(d,c):
    penalty=score(d,c)
    ratio=np.asarray([c[k]['close']/c[k]['n']for k in CLASSES])
    penalty+=np.dot([2.,3.,2.,2.,1.6,1.],np.r_[ratio[:4],1-ratio[4:]])
    # Penalize a missed or delayed first grasp and any regression in recovery.
    lag=np.array([x if x is not None else 18 for x in d['first']])
    penalty+=.03*np.maximum(lag-6,0.).sum()+.03*max(0,68-d['kept'])
    return round(float(penalty),6)
class Data:
    def __init__(self,b):
        assert b['sp']=='train' and b['desc']==read(D/'index.json')['data']['train']
        p=D/'train_context.pt'
        assert sha(p)==read(D/'train_context.json')['hash']
        c=load(p)
        a,raw,kind=jointdata('train')
        orig=vector(b['x'][0],b['stage'][0])
        self.x=go(torch.cat([orig,a]))
        self.z=go(torch.cat([c['logits'],raw]))
        self.k=go(torch.cat([torch.full((len(orig),),-1),kind]))
        self.h=go(torch.cat([history(c['state']),torch.zeros(len(a),4)]))
        valid=b['valid'];edge=b['aux']==0
        hist=c['state'][:,0].numpy()
        used=(b['aux']==1)&(hist==2)
        self.y=go(np.r_[((b['y']==0)&(hist==2)),np.isin(kind.numpy(),[5,6,11,12])]).long()
        self.eligible=go(np.r_[edge|used,np.ones(len(kind),bool)])
        self.norm=self.x[:len(orig)][go(valid)]
        idx=np.concatenate([v['ix'][np.searchsorted(v['row'],v['edges'][0]):np.searchsorted(v['row'],v['edges'][0])+4]for v in b['episodes']])
        idx=idx[valid[idx]]
        self.loc=self.x[go(idx)]
        self.groups=[]
        for active,n in [(valid,40),(edge,18),(used,18),((b['aux']>=2)&(abs(margin(c['logits']).numpy())<3.5),32)]:
            self.groups.append((go(np.flatnonzero(valid&active)),n))
        for t,n in enumerate([4,8,12,14,10,10,10,12,16,16,12,10,14]):
            j=go(np.flatnonzero(kind.numpy()==t))+len(orig)
            if t not in (5,6,11,12):
                hard=j[margin(self.z[j])>-2.]
                if len(hard):self.groups.append((hard,n//2));n-=n//2
            self.groups.append((j,n))
        assert sum(k for _,k in self.groups)==256
    def batches(self,n):
        return torch.cat([a[torch.randint(len(a),(n,k),device='cuda')]for a,k in self.groups],1)
    def loss(self,m,i,name):
        c,w,margin0,r=CONFIGS[name]
        x,k,y=self.x[i],self.k[i],self.y[i]
        base=margin(self.z[i])
        coeff,aux=m(x)
        dx=coeff[:,0]+(coeff[:,1:]*self.h[i]).sum(-1)
        s=dx+base
        prob=torch.sigmoid(s)
        sign=y.float()*2-1
        ce=F.softplus(1.35*(margin0-sign*s))/1.35
        vis=F.cross_entropy(aux,y,reduction='none')
        distill=dx.square()*.30+4*(prob-torch.sigmoid(base)).square()
        early=self.eligible[i].float()
        orig=c*distill*(3.-2*early)+.15*early*F.softplus(-sign*s)
        # Same-image, different pose negatives are deliberately excluded from visual-only supervision.
        teach=ce+.3*vis*(k<7)+.0025*dx.square()
        train=teach*(1.+(w-1.)*(k>=7))+r*(k>=0)*(1.-y.float())*F.softplus(dx+2.7)
        value=torch.where(k>=0,train,orig)+.0007*coeff.square().mean(-1)
        return value.mean(),torch.stack([value[:108].mean(),value[108:].mean(),dx.abs().mean()]).detach()
class Evaluate:
    def __init__(self,sp='val'):
        b=demo(sp);self.d=Demonstrations(b)
        self.sp=sp
        self.r=ContextReplay()
        self.x=go(torch.stack([vector(u,v)for u,v in zip(b['x'],b['stage'])]))
        self.obs,self.raw,self.kind=map(go,jointdata(sp))
    @torch.no_grad()
    def assess(self,m):
        m.eval()
        fn=lambda x:torch.cat([m(a)[0]for a in x.split(512)])
        dx=fn(self.x.flatten(0,1)).reshape(*self.x.shape[:2],5)
        v=self.d.run(self.r,dx)
        c=grouped(self.raw,self.kind,fn(self.obs)[:,0])
        return dict(val=v,probes=c,cost=rank(v,c))
def train(tag,smoke=False):
    seed(2223);meta=audit()
    data=Data(demo('train'))
    v=Evaluate()
    m=OffsetHead(data.x.shape[-1]).cuda()
    m.moments(data.norm);m.reference(data.loc)
    base=v.assess(m)
    assert base['val']==read(D/'a23_reference.json')['val']
    cfg=SETTINGS
    parameters=sum(t.numel()for t in m.parameters())
    print('start',tag,parameters,base['cost'],flush=True)
    start=time.time()
    opt=torch.optim.AdamW(m.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg['steps']*cfg['epochs'],eta_min=cfg['lr_min'])
    history=[];best=None;count=0
    for ep in range(1,2 if smoke else 31):
        m.train();stats=[]
        for ids in data.batches(4 if smoke else 81):
            opt.zero_grad(set_to_none=True)
            loss,detail=data.loss(m,ids,tag)
            loss.backward()
            norm=nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True)
            opt.step();sched.step()
            stats.append(torch.cat([loss.detach().view(1),detail,norm.view(1)]));count+=1
        row=dict(epoch=ep,steps=count,loss=torch.stack(stats).mean(0).tolist(),**v.assess(m))
        history.append(row);b=row['val']
        print(tag,ep,count,round(row['loss'][0],4),row['cost'],b['first12'],b['full'],b['kept'],
            [a['close']for a in row['probes'].values()],flush=True)
        if best is None or row['cost']<best['cost']:
            best=row
            if not smoke:
                params={k:t.cpu()for k,t in m.state_dict().items()}
                h=pack(tag+'_best.pt',dict(parent=sha(A23),tag=tag,dim=data.x.shape[-1],params=params,steps=count))
        if not smoke:save(tag+'_history.json',history)
    if smoke:
        assert count==4 and row['loss'][3]>0 and np.isfinite(row['loss']).all()
        save('smoke_offsets.json',dict(reference=base,smoke=row))
    else:
        assert count==2430 and meta==audit() and np.isfinite([z['loss'] for z in history]).all()
        save(tag+'_done.json',dict(config=dict(cfg,seed=2223),params=parameters,variant=CONFIGS[tag],tag=tag,updates=count,
              elapsed=time.time()-start,peak_mib=torch.cuda.max_memory_reserved()/2**20,best=best,sha=h,reference=base))
    print('PASS',tag,flush=True)
if __name__=='__main__':train(sys.argv[1],'--smoke'in sys.argv)
