"""Isolated training-mode equivalence check. Never writes the training state."""
from pathlib import Path
import sys,statistics
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from learn import *
from pretrain import snap
OUT=Path(__file__).resolve().parent

def main():
    c=read(ROOT/'run_config.json')
    assert all(sha(ROOT/k)==v for k,v in c['implementation'].items())
    seed(c['seed'])
    ds=Sources(False)
    data=Windows(ds,'train')
    ck=torch.load(ROOT/'resume.pt',map_location='cpu',mmap=True,weights_only=True)
    assert ck['cfg']==c
    seq=DistributedSampler(data,num_replicas=1,rank=0,shuffle=True)
    seq.set_epoch(ck['epoch_index'])
    ids=list(seq)[ck['offset']*10:ck['offset']*10+10]
    assert len(ids)==10
    host=torch.utils.data.default_collate([data[i] for i in ids])
    print('loaded batch for optimizer step',ck['scheduler']['last_epoch']+1)
    assert torch.cuda.mem_get_info()[0]/2**20>16384
    net=Policy(c,checkpoint=True).cuda().train()
    params=snap(net)
    assert set(params)==set(ck['params'])
    for k,v in params.items():v.copy_(ck['params'][k])
    b=to_gpu(host)
    opt,sch=make_optimizer(net,c,c['steps_per_epoch'])
    active={k:p for k,p in net.named_parameters()if p.requires_grad}
    print('ready',now())
    reports=[]
    reference=None
    for use in [True,False]:
        if not use:net.vision.gradient_checkpointing_disable()
        assert net.vision.is_gradient_checkpointing==use
        for k,v in params.items():v.copy_(ck['params'][k])
        opt,sch=make_optimizer(net,c,c['steps_per_epoch'])
        opt.load_state_dict(ck['optimizer']);sch.load_state_dict(ck['scheduler'])
        torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state(ck['device_rng'])
        torch.cuda.reset_peak_memory_stats()
        loss,grad,lr=update(net,b,opt,sch,10)
        torch.cuda.synchronize()
        result={'recompute':use,'loss':float(loss),'grad_norm':float(grad),'lr':lr,'peak_MiB':round(torch.cuda.max_memory_allocated()/2**20)}
        state={k:p.cpu().clone() for k,p in params.items()}
        grads={k:v.grad.detach().cpu().clone() for k,v in active.items()if v.grad is not None}
        rng=torch.cuda.get_rng_state()
        if use:reference=(state,grads,rng)
        else:
            assert set(reference[1])==set(grads)
            result.update(grad_count=len(grads),max_grad_diff=max((g-reference[1][k]).abs().max().item() for k,g in grads.items()),
                max_param_diff=max((p-reference[0][k]).abs().max().item() for k,p in state.items()),
                rng_equal=torch.equal(rng,reference[2]))
        print('checks',result)
        times=[]
        for i in range(4):
            st=time.monotonic()
            update(net,b,opt,sch,10)
            torch.cuda.synchronize()
            times.append(time.monotonic()-st)
        result['median_s']=statistics.median(times)
        reports.append(result)
    x,y=reports
    ok=y['max_grad_diff']==y['max_param_diff']==0.0 and y['rng_equal'] and x['loss']==y['loss']
    r=dict(ok=ok,at=now(),updates=ck['scheduler']['last_epoch'],batch_size=len(ids),runs=reports)
    (OUT/'comparison.json').write_text(json.dumps(r,indent=2))
    print(json.dumps(r))

if __name__=='__main__':main()
