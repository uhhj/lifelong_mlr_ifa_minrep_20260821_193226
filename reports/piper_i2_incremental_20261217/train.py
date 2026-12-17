"""Incremental run with one epoch per permutation and atomic resumable state."""
from adapt import *
from datetime import datetime
import fcntl
def now():return datetime.now().astimezone().isoformat(timespec='seconds')
def write_pt(name,obj):
    f=OUT/name
    torch.save(obj,f.with_suffix('.partial'))
    os.replace(f.with_suffix('.partial'),f)
def payload(net,epoch,step):
    return dict(epoch=epoch,updates=step,parent=PARENT,task='I2',prompt=PROMPT,
                action_units=CFG['input']['action_units'],decoder=net.state_dict())
def fingerprint():
    return {n:sha(OUT/n)for n in ['registry.json','index.json','encoder.json','train_ids.json','adapt.py','aligned.py','pool.py','encode.py','train.py']}
def run():
    assert read(OUT/'smoke.json')['peers']==0
    assert not (OUT/'done.json').exists()
    net,tr,va,info,neg,peers=setup()
    assert len(tr[1])==4567
    epochs=100
    steps=457
    opt,sched=optimizer(net,epochs*steps)
    order=sorted(range(4567),key=lambda i:str(i)+'.pt')
    random.Random(42).shuffle(order)
    order=torch.tensor(order,device='cuda')
    signature=fingerprint()
    spec=dict(parent=PARENT,epochs=epochs,steps=steps,batch=10,seed=42,optimizer=CFG['train']['optimizer'],
        schedule='linear per update',warmup=500,clip=100,gamma=.7,weight=.1,storage=.5,
        counts=read(OUT/'pool.json')['counts'],inputs=signature,training='temporal_transformer and policy_head',
        precision='FP32 incremental training, E10 BF16 frozen front end and validation decoder',start_task=3,demos=10,old_replay=0,val_frequency=1)
    save('protocol.json',spec)
    begin=0;offset=0;stats=torch.zeros(4,device='cuda',dtype=torch.float64)
    hist=[];best=float('inf')
    resume=OUT/'resume.pt'
    saved=None
    if resume.exists():
        old=torch.load(resume,map_location='cpu',weights_only=True,mmap=True)
        assert old['signature']==signature
        net.load_state_dict(old['decoder'])
        opt.load_state_dict(old['opt']);sched.load_state_dict(old['sched'])
        begin,offset=divmod(old['updates'],steps)
        stats.copy_(old['stats'])
        saved=old['rng']
        hist=old['history'];best=old['best']
        assert len(hist)==begin and sched.last_epoch==old['updates']
        del old
    else:
        assert not (OUT/'history.json').exists()
    net.train()
    static=order[:10].clone()
    def loss(static):
        opt.zero_grad(set_to_none=True)
        bc,aux,total=objective(net,tr,static,peers)
        total.backward()
        norm=nn.utils.clip_grad_norm_(net.parameters(),100.,foreach=True)
        return torch.stack([bc.detach(),aux.detach(),total.detach(),norm.detach()])
    graphs={}
    params=list(net.parameters())
    if '--eager' not in sys.argv:
        stream=torch.cuda.Stream()
        for n in [10,7]:
            indices=order[:n].clone()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):vals=loss(indices)
            torch.cuda.current_stream().wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                vals=loss(indices)
            graph.replay()
            assert torch.isfinite(vals).all()
            graphs[n]=(graph,indices,vals,[p.grad for p in params])
    if saved is not None:torch.cuda.set_rng_state(saved)
    else:torch.cuda.manual_seed(42)
    start=time.monotonic()
    first=begin*steps+offset
    def progress(step,epoch,n,sums):
        elapsed=time.monotonic()-start
        bc,ifa,all_loss,grad=(sums/n).tolist()
        status=dict(observed=now(),pid=os.getpid(),step=step,epoch=epoch,batch=n,total=steps*epochs,
            seconds=round(elapsed,2),rate=round((step-first)/elapsed,3),bc=bc,ifa=ifa,loss=all_loss,
            grad=grad,lr=opt.param_groups[0]['lr'],graph=bool(graphs),peak_mib=torch.cuda.max_memory_reserved()/2**20)
        assert all(math.isfinite(v)for v in [bc,ifa,all_loss,grad])
        save('progress.json',status)
        return status
    def checkpoint(step,epoch):
        torch.cuda.synchronize()
        assert sched.last_epoch==step
        write_pt('resume.pt',dict(**payload(net,epoch,step),opt=opt.state_dict(),sched=sched.state_dict(),
                 stats=stats,rng=torch.cuda.get_rng_state(),history=hist,best=best,signature=signature))
    print('start',now(),first,'cuda_graph',bool(graphs),flush=True)
    for ep in range(begin,epochs):
        net.train()
        it=order[torch.randperm(len(order),generator=torch.Generator().manual_seed(ep)).cuda()]
        for j in range(offset,steps):
            row=it[j*10:j*10+10]
            if not graphs:vals=loss(row)
            else:
                graph,static,vals,grads=graphs[len(row)]
                static.copy_(row)
                if j==0 or j==steps-1 or j==offset:
                    for par,g in zip(params,grads):par.grad=g
                graph.replay()
            opt.step()
            sched.step()
            stats+=vals
            step=ep*steps+j+1
            if step in [1,50,300]or step%200==0 or j+1==steps:
                progress(step,ep+1,j+1,stats)
            if step in [50,300] or step%1000==0 and j+1!=steps:
                checkpoint(step,ep+1)
        offset=0
        metrics=report(net,va)
        status=progress(step,ep+1,steps,stats)
        counts=torch.bincount(tr[4][it.flatten()],minlength=4).tolist()
        assert counts==[0,0,0,4567]
        record=dict(epoch=ep+1,updates=step,nll=status['bc'],ifa=status['ifa'],loss=status['loss'],counts=counts,val=metrics)
        hist.append(record)
        if metrics['I2']['nll']<best:
            best=metrics['I2']['nll']
            write_pt('lowest_i2_val.pt',payload(net,ep+1,step))
        if ep<10 or (ep+1)%5==0:
            write_pt('epoch%03d.pt'%(ep+1),payload(net,ep+1,step))
        stats.zero_()
        checkpoint(step,ep+1)
        save('history.json',hist)
        print(now(),ep+1,step,status['loss'],metrics['I2'],flush=True)
    assert sha(ROOT/'ep009.pt')==PARENT
    assert all(torch.isfinite(x).all()for x in net.parameters())
    local=keep(4567)
    chosen=read(OUT/'train_ids.json')['I2']
    save('replay_i2_ids.json',[chosen[i] for i in local])
    save('done.json',dict(completed=now(),updates=step,parent=PARENT,final=sha(OUT/'epoch100.pt'),
         best_i2=sha(OUT/'lowest_i2_val.pt'),epoch_i2=min(hist,key=lambda x:x['val']['I2']['nll'])['epoch'],
         history=sha(OUT/'history.json'),storage=sha(OUT/'replay_i2_ids.json')))
if __name__=='__main__':
    with (OUT/'trainer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
