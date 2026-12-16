"""Continue the existing run; retain forward activations where GPU memory allows."""
from pathlib import Path
import sys,signal
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from learn import *
import fcntl,subprocess,traceback
OUT=Path(__file__).resolve().parent
locked=False

def own(pid):
    proc=Path('/proc')/str(pid)
    return (proc/'cwd').resolve()==ROOT and (proc/'cmdline').read_bytes().split(b'\0')[1:4]==[b'-B',b'-u',b'pretrain.py']

def stage(c,net,opt,sch,n,lock):
    global locked
    source=ROOT/'resume.pt'
    pid=int((ROOT/'mlr100run01.pid').read_text())
    def available():
        assert own(pid) and pid==1627073
        usage=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
        freed=sum(int(row.split(',')[1])for row in usage.splitlines()if row.split(',')[0].strip()==str(pid))
        projected=(torch.cuda.mem_get_info()[0]+torch.cuda.memory_reserved())/2**20+freed
        print(now(),'expected available MiB after handover',int(projected),'including previous allocation',freed)
        assert projected>2300
    def restore(ck):
        assert ck['cfg']==c
        assert set(snap(net))==set(ck['params'])
        for k,p in snap(net).items():p.copy_(ck['params'][k])
        opt.load_state_dict(ck['optimizer'])
        sch.load_state_dict(ck['scheduler'])
        torch.set_rng_state(ck['rng'])
        torch.cuda.set_rng_state(ck['device_rng'])
        torch.cuda.synchronize()
        assert sch.last_epoch==ck['epoch_index']*n+ck['offset']
        assert sum(ck['seen'])==ck['offset']*c['train']['batch_size']
    if '--handover' in sys.argv:
        assert read(OUT/'comparison.json')['ok']
        available()
        before=torch.load(source,map_location='cpu',mmap=True,weights_only=True)
        restore(before)
        del before
        print(now(),'waiting for new complete checkpoint after',sch.last_epoch)
        inode=source.stat().st_ino
        t=time.monotonic()
        while source.stat().st_ino==inode:
            if not own(pid) or time.monotonic()-t>720:raise RuntimeError('No handover checkpoint')
            time.sleep(.05)
        available()
        ck=torch.load(source,map_location='cpu',mmap=True,weights_only=True)
        update_no=ck['epoch_index']*n+ck['offset']
        st=read(ROOT/'progress.json')
        assert st['updates']==update_no and update_no>sch.last_epoch
        assert st['micro']==10
        restore(ck)
        assert source.stat().st_ino!=inode and own(pid)
        assert read(ROOT/'progress.json')['updates']==update_no
        backup=OUT/('handover_step%d.pt'%update_no)
        os.link(source,backup)
        receipt={'previous_pid':pid,'next_pid':os.getpid(),'updates':update_no,'handover_time':now(),
                 'epoch_index':ck['epoch_index'],'offset':ck['offset'],'scheduler':sch.last_epoch,
                 'base_source_sha':sha(ROOT/'pretrain.py'),'source_sha':sha(Path(__file__)),
                 'seen':ck['seen'],'prior_elapsed_s':st['elapsed_s'],'next_lr':opt.param_groups[0]['lr'],
                 'change':'keep vision activations for backward; same optimizer, target, batching, examples and RNG'}
        dump('throughput/handover.json',receipt)
        print('handover',receipt)
        assert own(pid)
        os.kill(pid,signal.SIGTERM)
    else:
        assert not own(pid)
        ck=torch.load(source,map_location='cpu',mmap=True,weights_only=True)
        restore(ck)
    fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
    locked=True
    assert read(ROOT/'progress.json').get('updates',sch.last_epoch)==sch.last_epoch or '--handover' not in sys.argv
    with (OUT/('gpu_'+str(os.getpid())+'.log')).open('x') as logfile:
        subprocess.Popen([sys.executable,'-B','-u',str(ROOT/'gpu_usage.py'),str(os.getpid())],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=logfile,stderr=subprocess.STDOUT,start_new_session=True)
    dump('active_runtime.json',dict(pid=os.getpid(),started_at=now(),resumed_from=sch.last_epoch,
        runtime=str(Path(__file__).relative_to(ROOT)),sha=sha(Path(__file__)),initial_recompute=False,images='mmap'))
    return ck

def atomic(name,value):
    tmp=ROOT/(name+'.part')
    torch.save(value,tmp)
    os.replace(tmp,ROOT/name)

def snap(net):
    return {k:p.detach() for k,p in net.named_parameters() if p.requires_grad}

def main(lock):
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
    assert '--resume' in sys.argv
    # File-backed image arrays, no full anonymous RAM copy.
    ds=Sources(False)
    print(now(),'file-backed RGB, same window indices',flush=True)
    dl=loader(ds,'train',c)
    n=len(dl);end=train['n_epochs']
    c['input']['action_units']=ds.unit.tolist()
    c['steps_per_epoch']=n
    c['total_steps']=n*end
    assert n==2696 and end==100
    assert c==read(ROOT/'run_config.json')
    class ContinueSampler:
        def __init__(self,base):
            self.base=base;self.skip=0
        def __iter__(self):
            from itertools import islice
            return islice(iter(self.base),self.skip,None)
        def __len__(self):return len(self.base)-self.skip
    resume_sampler=ContinueSampler(dl.sampler)
    dl.batch_sampler.sampler=resume_sampler
    # All eight workers run CPU-only. The sampler uses the upstream epoch seed.
    dl.sampler.set_epoch(0)
    it=iter(dl)
    net=Policy(c,checkpoint=False).cuda().train()
    opt,sch=make_optimizer(net,c,n)
    first=0;offset=0;history=[];sumloss=0.;seen=[0,0,0]
    ck=stage(c,net,opt,sch,n,lock)
    first,offset,history,sumloss,seen=[ck[k]for k in ('epoch_index','offset','history','sumloss','seen')]
    del ck
    assert sch.last_epoch==first*n+offset
    recompute=False
    print(now(),'ready',n,end,first,offset,ds.unit)
    start=time.monotonic()
    for epoch in range(first,end):
        dl.sampler.set_epoch(epoch)
        if epoch!=first:offset=0
        resume_sampler.skip=offset*train['batch_size']
        assert len(dl)==n-offset
        it=iter(dl)
        total=torch.tensor(sumloss,device='cuda',dtype=torch.float64)
        counts=torch.tensor(seen,device='cuda',dtype=torch.long)
        epoch_start=time.monotonic();tick=epoch_start
        for step,batch in enumerate(it,offset+1):
            batch=to_gpu(batch)
            size=len(batch[2])
            assert size==(10 if step<n else 8)
            free,capacity=torch.cuda.mem_get_info() if step==offset+1 or step%10==0 else (None,None)
            if free is not None:
                headroom=(free+torch.cuda.memory_reserved())/2**20
                micro=10 if headroom>5800 else (5 if headroom>3100 else 2)
                keep=headroom>=15100
                if recompute and keep:net.vision.gradient_checkpointing_disable()
                if not recompute and not keep:
                    net.vision.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
                    torch.cuda.empty_cache()
                recompute=not keep
            loss,gn,lr=update(net,batch,opt,sch,micro)
            total+=loss.detach().double()*size
            counts+=torch.stack([(batch[2]==k).sum() for k in range(3)])
            updates=epoch*n+step
            assert sch.last_epoch==updates
            if step-offset in (1,5,10,25,50,100,101,150,200,250,300) or step%100==0 or step==n or time.monotonic()-tick>60:
                torch.cuda.synchronize()
                tick=time.monotonic()
                info=dict(time=now(),phase='train',epoch=epoch+1,epochs=end,step=step,steps=n,
                      updates=updates,total_steps=n*end,elapsed_s=round(tick-epoch_start,3),
                      from_step=offset,examples=counts.tolist(),nll=float(total)/int(counts.sum()),
                      grad=float(gn),lr=lr,micro=micro,batch=train['batch_size'],
                      pid=os.getpid(),recompute=recompute,peak_mib=round(torch.cuda.max_memory_allocated()/2**20))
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
            if step%300==0 or step==n or updates==50 or (epoch==first and step-offset in (10,50,100,150,200,250,300) and step%300 not in range(270,300)):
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
        try:main(lock)
        except BaseException as ex:
            dump(('error_' if locked else 'throughput/prepare_error_')+str(os.getpid())+'.json',dict(reason=repr(ex),time=now()))
            raise
