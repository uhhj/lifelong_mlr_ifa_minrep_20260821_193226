"""Offline PiPER pretraining with author defaults, a single GPU and no early stopping."""
from learn import *
import fcntl,subprocess,traceback
def atomic(name,value):
    tmp=ROOT/(name+'.part')
    torch.save(value,tmp)
    os.replace(tmp,ROOT/name)

def snap(net):
    return {k:p.detach() for k,p in net.named_parameters() if p.requires_grad}

def main():
    c=config();train=c['train'];seed(c['seed'])
    assert read(ROOT/'smoke.json')['config']==c
    assert read(ROOT/'inputs.json')['goal']==sha(REF/'goal_multitask_model_ep96.pth')
    c['implementation']={k.name:sha(k) for k in ROOT.glob('*.py')}
    c['clip_sha']=sha(ROOT/'clip_base_sha256.json')
    c['index_sha']=sha(ROOT/'windows.npz')
    c['source_pins']=sha(ROOT/'inputs.json')
    assert not (ROOT/'finished.json').exists()
    assert ('--resume' in sys.argv)==(ROOT/'resume.pt').exists()
    print(now(),'initializing',os.getpid())
    dump('progress.json',dict(phase='initialization',pid=os.getpid(),time=now()))
    ds=Sources(True)
    dl=loader(ds,'train',c)
    n=len(dl);end=train['n_epochs']
    c['input']['action_units']=ds.unit.tolist()
    c['steps_per_epoch']=n
    c['total_steps']=n*end
    assert n==2696 and end==100
    dump('run_config.json',c)
    # All eight workers run CPU-only. The sampler uses the upstream epoch seed.
    dl.sampler.set_epoch(0)
    it=iter(dl)
    net=Policy(c,checkpoint=True).cuda().train()
    opt,sch=make_optimizer(net,c,n)
    first=0;offset=0;history=[];sumloss=0.;seen=[0,0,0]
    if '--resume' in sys.argv:
        ck=torch.load(ROOT/'resume.pt',map_location='cpu',weights_only=True)
        assert ck['cfg']==c
        assert set(snap(net))==set(ck['params'])
        for k,p in snap(net).items():p.copy_(ck['params'][k])
        opt.load_state_dict(ck['optimizer'])
        sch.load_state_dict(ck['scheduler'])
        first,offset,history,sumloss,seen=[ck[k]for k in ('epoch_index','offset','history','sumloss','seen')]
        torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state(ck['device_rng'])
        del ck
    else:assert all(not v.any() for k,v in snap(net).items() if 'lora_B' in k)
    assert sch.last_epoch==first*n+offset
    print(now(),'ready',n,end,first,offset,ds.unit)
    start=time.monotonic()
    for epoch in range(first,end):
        dl.sampler.set_epoch(epoch)
        if epoch or first:it=iter(dl)
        if epoch==first and offset:
            for _ in range(offset):next(it)
        else:offset=0
        total=torch.tensor(sumloss,device='cuda',dtype=torch.float64)
        counts=torch.tensor(seen,device='cuda',dtype=torch.long)
        epoch_start=time.monotonic();tick=epoch_start
        for step,batch in enumerate(it,offset+1):
            batch=to_gpu(batch)
            size=len(batch[2])
            assert size==(10 if step<n else 8)
            free,capacity=torch.cuda.mem_get_info() if step==offset+1 or step%100==0 else (None,None)
            if free is not None:
                headroom=(free+torch.cuda.memory_reserved())/2**20
                micro=10 if headroom>5800 else (5 if headroom>3100 else 2)
            loss,gn,lr=update(net,batch,opt,sch,micro)
            total+=loss.detach().double()*size
            counts+=torch.stack([(batch[2]==k).sum() for k in range(3)])
            updates=epoch*n+step
            assert sch.last_epoch==updates
            if step-offset in (1,5,10,25,50) or step%100==0 or step==n or time.monotonic()-tick>60:
                torch.cuda.synchronize()
                tick=time.monotonic()
                info=dict(time=now(),phase='train',epoch=epoch+1,epochs=end,step=step,steps=n,
                      updates=updates,total_steps=n*end,elapsed_s=round(tick-epoch_start,3),
                      from_step=offset,examples=counts.tolist(),nll=float(total)/int(counts.sum()),
                      grad=float(gn),lr=lr,micro=micro,batch=train['batch_size'],
                      peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
                dump('progress.json',info);print(json.dumps(info))
            if step==n:
                assert counts.tolist()==[9237,8499,9222]
                rec=dict(epoch=epoch+1,index=epoch,updates=updates,nll=float(total)/26958,
                       seconds=round(time.monotonic()-epoch_start,2),start_step=offset,lr=lr,time=now())
                history.append(rec)
                if epoch%3==0 or epoch==end-1:
                    atomic('ep%03d.pt'%epoch,dict(params=snap(net),cfg=c,epoch_index=epoch,updates=updates))
                dump('history.json',history)
                print('EPOCH',json.dumps(rec))
            if step%300==0 or step==n or updates==50:
                atomic('resume.pt',dict(cfg=c,params=snap(net),optimizer=opt.state_dict(),scheduler=sch.state_dict(),
                    rng=torch.get_rng_state(),device_rng=torch.cuda.get_rng_state(),history=history,
                    epoch_index=epoch+int(step==n),offset=0 if step==n else step,
                    seen=[0,0,0] if step==n else counts.tolist(),sumloss=0. if step==n else float(total)))
        seen=[0,0,0];sumloss=0.
    assert len(history)==end and sch.last_epoch==n*end
    result=dict(phase='complete',time=now(),epochs=end,updates=n*end,final_epoch_index=end-1,final_sha=sha(ROOT/('ep%03d.pt'%(end-1))))
    dump('finished.json',result);dump('progress.json',result);print('COMPLETE',result)

if __name__=='__main__':
    with (ROOT/'train.lock').open('a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main()
        except BaseException as ex:
            dump('error_'+str(os.getpid())+'.json',dict(reason=repr(ex),time=now()))
            raise
