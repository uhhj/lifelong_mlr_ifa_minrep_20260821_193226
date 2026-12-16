from pi_policy import *
from contextlib import nullcontext
import datetime
def now():return datetime.datetime.now().astimezone().isoformat()
def make_optimizer(net,c,steps):
    opt=torch.optim.AdamW([v for v in net.parameters() if v.requires_grad],**c['train']['optimizer']['kwargs'],fused=True)
    sched=c['train']['scheduler']['kwargs']
    scale=make_linear_schedule_with_warmup(sched['warmup_steps'],steps*c['train']['n_epochs'])
    return opt,torch.optim.lr_scheduler.LambdaLR(opt,scale,last_epoch=sched['last_epoch'])

def update(net,batch,opt,sch,micro):
    imgs,q,k,y,m,_=batch
    n=len(k)
    opt.zero_grad(set_to_none=True)
    total=torch.zeros((),device='cuda')
    for j in range(0,n,micro):
        v=slice(j,j+micro)
        mix=net(imgs[v],q[v],k[v])
        loss=net.nll(mix,y[v],m[v]).sum()
        (loss/n).backward()
        total+=loss.detach()
    grad=nn.utils.clip_grad_norm_(net.parameters(),net.cfg['train']['grad_clip'],error_if_nonfinite=True)
    lr=opt.param_groups[0]['lr']
    opt.step()
    sch.step()
    return total/n,grad,lr

def trainable(net):return {k:v.detach()for k,v in net.named_parameters() if v.requires_grad}
def to_gpu(batch):return tuple(a.cuda(non_blocking=True) for a in batch)

def smoke(micro):
    cfg=config();seed(cfg['seed'])
    ds=Sources(False)
    print('input',ds.unit,flush=True)
    data=Windows(ds,'train')
    net=Policy(cfg,checkpoint=True).cuda().train()
    net_params=trainable(net)
    layers=['vision.','text.','state_encoder.','temporal_transformer.','policy_head.','film_scale.']
    assert all('lora_' in k for k in net_params if k.startswith(('vision.','text.')))
    assert sum('lora_B' in k for k in net_params)==48
    assert all(torch.count_nonzero(v)==0 for k,v in net_params.items() if 'lora_B' in k)
    chosen={s:next(k for k in net_params if k.startswith(s) and ('lora_B' in k if s in layers[:2] else 'weight' in k and 'wte.' not in k))for s in layers}
    before={k:net_params[k].clone() for k in chosen.values()}
    steps=math.ceil(len(data)/cfg['train']['batch_size'])
    opt,sch=make_optimizer(net,cfg,steps)
    starts=np.cumsum([0]+[read(ROOT/'index.json')['splits'][k]['train']['windows']for k in NAMES[:-1]])
    pos=[s+u for s in starts for u in (1,2,3)]+[4]
    batch=to_gpu(torch.utils.data.default_collate([data[int(i)]for i in pos]))
    assert len(batch[2])==10 and len(set(batch[2].tolist()))==3
    print('check 10',chosen)
    vals=[]
    for step in range(3):
        loss,gn,lr=update(net,batch,opt,sch,micro)
        assert math.isfinite(float(loss)) and math.isfinite(float(gn))
        print(step,float(loss),float(gn),lr,'allocated',torch.cuda.max_memory_allocated()//2**20,'reserved',torch.cuda.max_memory_reserved()//2**20)
        vals.append([float(loss),float(gn),lr])
    changes={s:float((net_params[k]-before[k]).abs().max()) for s,k in chosen.items()}
    print('changes',changes)
    assert all(x>0 for x in changes.values())
    net.eval()
    with torch.no_grad():
        m=net(*[z[:1] for z in batch[:3]])
        assert torch.isfinite(m.mean).all()
    dump('smoke.json',dict(micro=micro,n=10,steps=steps,changed=changes,checks=vals,
        max_allocated=torch.cuda.max_memory_allocated(),config=cfg,trainable=sum(p.numel()for p in net_params.values())))
    print('smoke passed')
if __name__=='__main__':smoke(int(sys.argv[1]))
