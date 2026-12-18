"""Paired training of causal, jaw-only variants. Validation chooses every checkpoint."""
from rollout import *
import time
ORDER=['A1','A2','A3']
WEIGHTS=dict(full=.25,approach=.15,hold=.15,steady=.20,kept=.15,next=.10)
def configuration():
    return dict(init=PARENT,A0=A0,base=PIN,seed=1816,epochs=30,steps=81,batch=256,clip=32,clips=8,
        variants=ORDER,lr_backbone=.00012,lr_context=.0012,lr_min=.000005,weight_decay=.01,
        group_schedule='A1 teacher, A2/A3 1/15 to 15/15 sampled own then own',
        selection=WEIGHTS,tie=['more passed segments','fewer extra switches','earlier epoch'],
        targets=[5,30,55],units='mm',lag_ms=[350,700],route='causal M3 prior decisions')
def snapshot(m):
    return {k:v.detach().cpu().clone() for k,v in m.named_parameters() if v.requires_grad}
def restore(m,weights):
    target={k:v for k,v in m.named_parameters() if v.requires_grad}
    assert set(weights)==set(target)
    with torch.no_grad():
        for key,value in target.items():value.copy_(weights[key])
def optimizer(m):
    cfg=configuration()
    core=[p for p in m.core.parameters() if p.requires_grad]
    extra=[p for k,p in m.named_parameters() if p.requires_grad and not k.startswith('core.')]
    assert not any(p.requires_grad for p in m.stage_model.parameters())
    assert sum(p.numel()for p in core+extra)==sum(p.numel()for p in m.parameters() if p.requires_grad)
    opt=torch.optim.AdamW([{'params':core,'lr':cfg['lr_backbone']},{'params':extra,'lr':cfg['lr_context']}],
          weight_decay=cfg['weight_decay'],fused=True)
    return opt,torch.optim.lr_scheduler.CosineAnnealingLR(opt,30*81,eta_min=cfg['lr_min'])

class Feedback:
    """Sampled histories are detached labels for the second, differentiable pass."""
    def __init__(self,m):
        self.m=m
        self.graph=None
    @torch.no_grad()
    def run(self,z,w,f,t,y,s,inj,own):
        state=s
        contexts=[];prev=[]
        for j in range(32):
            predicted,c,_=self.m.step(z[:,j],w[:,j],f[:,j],t[:,j],state,-torch.ones_like(y[:,j]))
            contexts.append(c)
            prev.append(state[:,0])
            choice=torch.where(own,predicted,y[:,j].float())
            # -2 means the request did not take effect. 0/1 denote an erroneous prior.
            code=inj[:,j]
            sent=torch.where(code==-2,state[:,0],torch.where(code>=0,code.float(),choice))
            state=advance(state,sent,t[:,j],w[:,j,0])
        return torch.stack(contexts,1),torch.stack(prev,1)
    @torch.no_grad()
    def sample(self,*values):
        if self.graph is None:
            self.args=tuple(v.detach().clone()for v in values)
            stream=torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):self.run(*self.args)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):self.result=self.run(*self.args)
        for src,dst in zip(values,self.args):dst.copy_(src.detach())
        self.graph.replay()
        return self.result

def loss(m,fb,batch,smoke=False):
    x,w,f,t,y,phase,s,inj,own=batch
    z=m.encode(x,w)
    args=(z.detach(),w,f,t,y,s,inj,own)
    ctx,prior=fb.sample(*args)
    if smoke:
        a,b=fb.run(*args)
        assert torch.equal(b,prior)and torch.allclose(a,ctx,atol=1e-6)
        assert torch.equal(prior[:,0],s[:,0])
    logits=m.logits(z,prior,ctx)
    opened=(prior==2)
    want=y==2
    lab=torch.where(opened==want,1,torch.where(want,2,0))
    ce=F.cross_entropy(logits.flatten(0,1),lab.flatten(),reduction='none').view_as(y)
    p=logits.softmax(-1)
    pred_open=torch.where(opened,1-p[:,:,0],p[:,:,2])
    fail=torch.where(want,1-pred_open,pred_open)
    event=opened!=want
    # Protect early and post-release holds as well as recovery events.
    same=y[:,1:]==y[:,:-1]
    flip=pred_open[:,1:]*(1-pred_open[:,:-1])+pred_open[:,:-1]*(1-pred_open[:,1:])
    loss=(ce*(1+event.float()*2)).mean()+.65*fail.amax(1).mean()
    loss+=.75*(flip*same*(1+2*event[:,:-1].float())).mean()
    if m.name=='A3':
        aux=m.aux(z[...,192:])
        loss+=.15*F.cross_entropy(aux.flatten(0,1),phase.flatten())
    return loss
def dataset():
    data,d=split_data('train')
    index=ClipIndex(data,d)
    starts=teacher_start(data,d)
    val,vd=split_data('val')
    ev=DemoEval(val,vd)
    return data,index,starts,ev

def seed(n=1816):
    torch.manual_seed(n)
    torch.cuda.manual_seed_all(n)
    np.random.seed(n)
def trainables(m):
    return sum(p.numel()for p in m.parameters()if p.requires_grad)
def smoke(s,ctx):
    check()
    data,index,starts,ev=dataset()
    r=Runner(Jaw('A0',ctx))
    result=ev.run(r,matched=True)
    prior=read(CHAIN/'selection.json')['best']
    c=result['counts']
    assert [c['full'],c['segment'],c['approach']]==[prior['chain'][t]for t in ['episodes','segments','approach']]
    assert [c['hit'],c['opportunity']]==prior['counts']['recovery']
    info=dict(protocol=configuration(),sampler=index.note,A0=ev.run(r),A0_matched=result,smoke={})
    print('A0 matched',result,flush=True)
    for k in ORDER:
        seed();m=Jaw(k,ctx);m.train()
        before=snapshot(m)
        opt,_=optimizer(m)
        fb=Feedback(m)
        test=[]
        for it in [0,2429]:
            batch=index.batch(it,data,starts,k!='A1')
            opt.zero_grad(set_to_none=True)
            v=loss(m,fb,batch,True);v.backward()
            assert torch.isfinite(v)
            assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in m.parameters()if p.requires_grad)
            assert all(p.grad is None for p in m.stage_model.parameters())
            opt.step()
            test.append(float(v.detach()))
        # Batch-vs-step causal check including a perturbed future.
        m.eval()
        with torch.no_grad():
            x,w,f,t,y,ph,s0,inject,own=batch
            z=m.encode(x,w)
            u=Runner(m)
            history,_=u.decode(z,w,f,t,s0)
            xx=x.clone();xx[:,16:]=0
            ww=observations(xx)
            hh,_=u.decode(m.encode(xx,ww),ww,f,t,s0)
            assert torch.equal(hh[:,:17],history[:,:17])
            ctx0,p0=fb.sample(z,w,f,t,y,s0,torch.full_like(inject,-1),torch.ones_like(own))
            assert torch.equal(history[:,:-1,0],p0)
            if k=='A3':
                alt=encode_seq(m,x[:,16:],w[:,16:],z[:,15])
                delta=(z[:,16:]-alt).abs()
                print('GRU prefix delta',delta[:,:,:192].max().item(),delta[:,:,192:].max().item(),delta[:,:,192:].mean().item(),'full precision')
                h2,_=u.decode(alt,w[:,16:],f[:,16:],t[:,16:],history[:,16])
                print('GRU split actions changed',torch.sum(h2[:,:,0]!=history[:,16:,0]).item())
                assert torch.allclose(z[:,16:],alt,atol=1e-5) and torch.equal(h2,history[:,16:])
            info['smoke'][k]=dict(loss=test,params=trainables(m),causal=True,
               applied=bool(any(not torch.equal(before[n],v)for n,v in snapshot(m).items())))
            if k=='A3':info['smoke'][k].update(prefix_max=float(delta.max()),prefix_actions_equal=True)
            assert info['smoke'][k]['applied']
            print(k,info['smoke'][k],flush=True)
    check();station_audit(s);dump('smoke',info);print('done',flush=True)

def rank(report):
    c=report['counts']
    return (report['score'],c['segment'],-max(0,c['actual_events']-c['event_hits']))
def selected_model(name,ctx):
    m=Jaw(name,ctx)
    if name=='A0':return m.eval()
    path=ROOT/(name+'.pt')
    record=read(ROOT/(name+'.json'))
    assert sha(path)==record['weight_hash']
    item=load(path)
    assert (item['base'],item['parent'],item['name'],item['epoch'])==(PIN,PARENT,name,record['best']['epoch'])
    restore(m,item['params'])
    return m.eval()

def train(s,ctx,name):
    assert name in ORDER
    check();station_audit(s)
    proof=read(ROOT/'smoke.json')
    assert proof['protocol']==configuration()
    assert proof['smoke'][name]['causal'] and proof['smoke'][name]['applied']
    data,index,starts,ev=dataset()
    assert index.note==proof['sampler']
    seed();m=Jaw(name,ctx);opt,sched=optimizer(m)
    fb=Feedback(m);runner=Runner(m)
    assert trainables(m)==proof['smoke'][name]['params']
    assert not (ROOT/(name+'.json')).exists() and not (ROOT/(name+'.pt')).exists()
    history=[];best=None;fixed=None
    seed()
    for epoch in range(1,31):
        t0=time.monotonic()
        m.train()
        vals=[]
        for b in range(81):
            step=(epoch-1)*81+b
            batch=index.batch(step,data,starts,name!='A1')
            opt.zero_grad(set_to_none=True)
            v=loss(m,fb,batch)
            v.backward()
            opt.step();sched.step()
            vals.append(v.detach())
        z=torch.stack(vals)
        assert torch.isfinite(z).all()
        row=ev.run(runner)
        row.update(epoch=epoch,train_loss=float(z.mean()),updates=epoch*81)
        history.append(row)
        if best is None or rank(row)>rank(best):
            best=row
            fixed=snapshot(m)
        c=row['counts']
        print(name,epoch,'loss',round(row['train_loss'],6),'val',row['score'],
              'full,segments,kept,early',c['full'],c['segment'],c['kept'],c['early_frames'],
              'best',best['epoch'],'seconds',round(time.monotonic()-t0,2),flush=True)
    assert sched.last_epoch==2430
    restore(m,fixed)
    checked=ev.run(runner,record=True)
    assert checked['counts']==best['counts'] and checked['score']==best['score']
    mw=private(name,dict(name=name,params=fixed,base=PIN,parent=PARENT,epoch=best['epoch']))
    receipt=dict(name=name,best=best,weight_hash=mw,sampler_digest=index.note['index_sha'],
        parameter_count=trainables(m),epochs=history,peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20,
        updates=2430,training_windows=2430*256,smoke=sha(ROOT/'smoke.json'))
    dump(name,receipt)
    reloaded=ev.run(Runner(selected_model(name,ctx)))
    assert reloaded['counts']==best['counts']
    check();station_audit(s)
    print('done',name,best,flush=True)
def main():
    s=Path(sys.argv[1]);ch.setup()
    ctx=init_stage(s)
    if sys.argv[2]=='smoke':smoke(s,ctx)
    else:train(s,ctx,sys.argv[2])
if __name__=='__main__':main()
