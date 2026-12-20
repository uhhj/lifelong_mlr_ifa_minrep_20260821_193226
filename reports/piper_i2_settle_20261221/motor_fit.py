"""Independent training of the contact motion and phase module with a validation-only rank."""
from bridge_data import *
import gc
from collections import Counter
BUDGET=2430
BATCH=256
CASES=dict(local=dict(mlr=.0,vision=1.,drop=.08,direct=1.,dist=.42),
           joint=dict(mlr=.44,vision=1.,drop=.10,direct=1.,dist=.5),
           paired=dict(mlr=.24,vision=1.,drop=.12,direct=1.7,dist=.72))
def cfg(k):return CASES[k]
def review_set(sp):
    b=frozen(sp);a=examples(sp)
    u=dict(g=a['geo'].float(),con=a['con'].float(),cls=a['cls'].long(),truth=a['y'].float(),
        step=a['aux'].float(),src=a['type'].long(),sem=semantics(b['x']).float(),ids=a['id'].long(),ep=b['ep'])
    assert torch.isfinite(u['sem']).all()
    ns=u['cls'].shape[0]
    # Match phase coverage across models, retain native full-episode examples.
    prob=torch.zeros(ns)
    grp=torch.where((u['src']==0)&(u['cls']==ORIGINAL),9,u['src'])
    fractions=[.17,.10,.12,.14,.09,.09,.06,.06,.055,.115]
    for v,r in enumerate(fractions):
        s=grp==v
        assert s.sum()>0
        prob[s]=r/s.sum()
    u['weights']=prob
    u['parents']=read(D/'lock.json')['base']
    return u
def forward(model,v,ids):
    return model(v['g'][ids],v['sem'][v['ids'][ids]],v['con'][ids])
def loss(model,a,ix,name):
    spec=cfg(name)
    raw,pred,offset=forward(model,a,ix)
    lab=a['cls'][ix];y=a['truth'][ix]
    correct=pred[torch.arange(len(ix)),lab]
    kk=lab!=ORIGINAL
    # Keep a live gradient on the mixture as well as the selected contact action.
    soft=raw.softmax(1)
    agg=(soft[:,:,None]*pred).sum(1)
    scale=pred.new_tensor([1.45,1.3,1.35,1.,1.,1.])
    motion=F.smooth_l1_loss(correct*scale,y*scale,beta=.48,reduction='none').mean(1)
    mixed=F.smooth_l1_loss(agg*scale,y*scale,beta=.6,reduction='none').mean(1)
    aux=F.smooth_l1_loss(offset,a['step'][ix]/15.,beta=.5,reduction='none').mean(1)
    counter=(a['src'][ix]==1)|(a['src'][ix]==2)|(a['src'][ix]==3)
    sign=F.softplus(-correct[:,:2]*torch.sign(y[:,:2])*1.25)
    direction=(sign*(y[:,:2].abs()>.8)).mean(1)
    take=(lab==TAKE)
    flat=correct[:,[0,2]].square().mean(1)
    scores=F.cross_entropy(raw,lab,reduction='none',weight=raw.new_tensor([1.1,1.,1.45,1.45,1.1]))
    z=scores+(motion+.44*mixed)*kk*1.7+aux*.17*(lab==SEAT)+spec['direct']*.43*direction*counter+spec['dist']*flat*take
    return z.mean()
def met(x):return round(float(x),6)
@torch.no_grad()
def assess(m,a):
    m.eval()
    out=[forward(m,a,p)for p in torch.arange(len(a['g'])).split(512)]
    p,z,f=[torch.cat(chunk)for chunk in zip(*out)]
    t=a['cls'];kind=a['src'];y=a['truth'];mode=p.argmax(1)
    prob=p.softmax(1)
    z=z.clone();z[:,ORIGINAL]=0.
    motion=(prob[:,:,None]*z).sum(1)
    def mean(v,ix):return met(v[ix].float().mean())
    def group(ix):
        return dict(n=int(ix.sum()),correct=int((mode[ix]==t[ix]).sum()),p=mean(prob[torch.arange(len(t)),t],ix),
                    xyz=[mean(motion[:,d],ix)for d in range(3)],mae=mean((motion[:,:3]-y[:,:3]).abs().mean(1),ix))
    groups={k:group((kind==0)&(t==r))for r,k in enumerate(CATEGORIES[:3])}
    groups.update({str(k):group(kind==k)for k in range(1,9)})
    orig=(kind==0)&(t==ORIGINAL)
    retry=(kind==6)|(kind==7)
    early=(kind==0)&(t!=ORIGINAL)
    geo={};balanced=[]
    for tag,side in [('xplus',(kind==1)&(y[:,0]<-.8)),('xminus',(kind==1)&(y[:,0]>.8)),('depth',(kind==2)&(y[:,1]>.8))]:
        axis=int(tag=='depth')
        good=motion[:,axis]*torch.sign(y[:,axis])>.15
        acc=mean(good,side)
        geo[tag]=[int((good&side).sum()),int(side.sum()),acc]
        balanced.append(acc)
    # Paired visual perturbations must affect the policy in the learned direction.
    sense=motion[kind==4,1].reshape(-1,2)
    visual=met((sense[:,0]-sense[:,1]>.08).float().mean())
    n1=mean(prob[:,ORIGINAL],orig)
    n2=mean(prob[:,EMPTY],retry)
    spill=mean(prob[:,EMPTY],kind==0)
    cost=(.80*groups['seating']['mae']+.48*groups['onset']['mae']+
          .55*groups['3']['mae']+.25*groups['8']['mae']+1.25*(1.-n2)+
          8.*(1.-n1)+15*spill+.6*(1-np.mean(balanced))+.23*(1.-visual)+
          .65*(1.-mean(prob[:,TAKE]+prob[:,SEAT],early)))
    return dict(groups=groups,side=geo,visual=visual,retain=n1,retry=n2,leak=spill,
         recall=int(((mode==EMPTY)&retry).sum()),count=int(retry.sum()),
         fp=int(((mode==EMPTY)&(kind==0)).sum()),cost=round(float(cost),7))
def run(name,train,valid,smoke=False):
    seed(4416,False)
    spec=dict(geo=train['g'].shape[1],**{k:cfg(name)[k]for k in ('mlr','vision','drop')})
    m=Bridge(**spec)
    x=train['sem']
    m.center.copy_(x.mean(0));m.scale.copy_(x.std(0)+.10)
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.004)
    total=BUDGET if not smoke else 10
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.0022,total_steps=total,pct_start=.12,final_div_factor=22.)
    rx=torch.Generator().manual_seed(2113)
    draws=torch.multinomial(train['weights'],total*BATCH,replacement=True,generator=rx).reshape(total,BATCH)
    n=0;chosen=None;history=[];start=time.time()
    init=copy.deepcopy(m.state_dict())
    for step,ids in enumerate(draws,1):
        m.train();opt.zero_grad(set_to_none=True)
        err=loss(m,train,ids,name)
        assert torch.isfinite(err)
        err.backward()
        norm=nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True)
        opt.step();sch.step()
        if step%81==0 or step==total:
            v=assess(m,valid)
            item=dict(step=step,epoch=step//81,value=met(err),norm=met(norm),val=v)
            history.append(item)
            if not chosen or v['cost']<chosen['val']['cost']:
                chosen=item
                best=dict(spec=spec,params=copy.deepcopy(m.state_dict()),step=step,tag=name,parents=train['parents'])
            if step%405==0 or step==total:log(name,step,'batch',met(err),'val',v['cost'],'recall',v['recall'],'fp',v['fp'],'time',round(time.time()-start,2))
    assert not torch.equal(m.motion.weight,init['motion.weight'])
    reloaded=network(best)
    val=assess(reloaded,valid)
    assert abs(val['cost']-chosen['val']['cost'])<1.e-5
    counts=torch.bincount(train['src'][draws.flatten()])
    seen=len(torch.unique(train['ep'][train['ids'][draws.flatten()]]))
    res=dict(choice=chosen,tag=name,updates=total,sampled=counts,episodes=seen,
        seconds=round(time.time()-start,3),batch=BATCH,n_params=sum(v.numel()for v in m.parameters()),seed=4416)
    if not smoke:
        assert seen==50
        res['model']=pack(name+'_best.pt',best)
        save(name+'_history.json',history);save(name+'_fit.json',res)
    return res
def execute(smoke=False):
    seed(4416,False);audit()
    train=review_set('train');valid=review_set('val')
    result=[run(tag,train,valid,smoke) for tag in CASES]
    if smoke:save('smoke.json',result)
    else:
        best=min(result,key=lambda r:r['choice']['val']['cost'])
        save('motion_pick.json',dict(name=best['tag'],step=best['choice']['step'],sha=best['model'],
                val_cost=best['choice']['val']['cost'],compared=list(CASES)))
    log('PASS',len(result),smoke)
if __name__=='__main__':execute('smoke'in sys.argv)
