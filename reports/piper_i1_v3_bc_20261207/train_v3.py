"""I1 v3 paired training. No camera or control imports."""
import argparse
from copy import deepcopy
import hashlib, json, math, os
from pathlib import Path
from time import monotonic
import numpy as np
import torch
import train as T
from train import Cache, I1Policy, json_write, checkpoint_write, stamp

def probability(group,epoch):
    return 0. if group=='B' else min(.5,max(0.,(epoch-5)/30.))

class Dataset(Cache):
    def __init__(self,root):
        super().__init__(root)
        self.extra=np.load(root/'prefix.npy',mmap_mode='r',allow_pickle=False)
        self.rows=json.loads((root/'startup.json').read_bytes())
        self.gap=np.load(root/'gap_after.npy',allow_pickle=False)
        self.first={}
        self.length={}
        for j,(ep,row) in enumerate(zip(self.metadata['episodes'],self.rows)):
            assert ep['episode_id']==row['episode_id'] and ep['split']==row['split']
            if row['status']=='eligible' and ep['split']=='train':
                i=ep['start']
                self.first[i]=j
                self.length[i]=min(row['max_continuous_blocks_capped_at_5'],3)
                assert self.length[i]>=1 and not self.gap[i:i+8*self.length[i]-1].any()
        s=set(map(int,self.starts['train']))
        self.middle=np.array([i for i in sorted(s) if i+8 in s and i+16 in s and not self.gap[i-7:i+23].any()])
        assert len(self.first)==49 and len(self.middle)>0
        assert len(self.starts['train'])==10243 and self.extra.shape==(77,7,2,3,144,192)
        for k in ('prefix.npy','startup.json'):
            self.signature[k]=T.file_hash(root/k)
        self.sig=hashlib.sha256(self.middle.astype('<i8').tobytes()).hexdigest()

    def pack(self,ids,device):
        # Deduplicate overlapping video rows inside a microbatch. Virtual indices after N
        # refer only to the seven checked source rows before an episode's first label.
        N=len(self.images)
        h=ids[:,None]+np.arange(-7,1)
        first=np.zeros(len(ids),dtype=bool)
        for k,i in enumerate(ids):
            if i in self.first:
                first[k]=True
                h[k,:7]=N+7*self.first[i]+np.arange(7)
        u,rev=np.unique(h,return_inverse=True)
        rgb=self.images[u[u<N]]
        if u[-1]>=N:
            prefix=self.extra.reshape(-1,2,3,144,192)[u[u>=N]-N]
            rgb=np.concatenate([rgb,prefix])
        prior=self.command[np.maximum(0,ids-1)].copy()
        prior[first]=self.state[ids[first]]
        future=ids[:,None]+np.arange(8)
        return tuple(torch.as_tensor(x,device=device) for x in (rgb,rev.reshape(-1,8),self.state[ids],prior,self.command[future],self.valid[future]))

    def plans(self,epoch,group):
        rng=np.random.default_rng(13000+T.SEED+epoch)
        ids=T.epoch_order(self.starts['train'],epoch)
        # Rotate through shuffled sets of 49 starts; pair choices are identical in B and C.
        starts=np.concatenate([rng.permutation(list(self.first)) for _ in range(14)])[:640].reshape(320,2)
        middle=rng.choice(self.middle,size=(320,2),replace=True)
        draws=rng.random((320,4))
        pos=0
        for b in range(320):
            seeds=np.r_[starts[b],middle[b]]
            blocks=np.full((4,8),-1,dtype=np.int64)
            lens=np.array([self.length.get(i,3) for i in seeds])
            for k in range(3):
                pick=lens>k
                blocks[k,:4][pick]=seeds[pick]+8*k
            ordinary=blocks<0
            n=int(ordinary.sum())
            blocks[ordinary]=ids[pos:pos+n]
            pos+=n
            yield blocks,ordinary,draws[b]<probability(group,epoch)
        yield ids[pos:pos+3].reshape(1,3),np.ones((1,3),bool),np.zeros(4,bool)

def train_pass(m,cache,device,epoch,group,opt,ema,out,steps,smoke=False,force=None):
    m.train()
    start=monotonic()
    sums=torch.zeros(4,device=device)
    counts=np.zeros(2,dtype=np.int64)
    jitter_rng=np.random.default_rng(3000+T.SEED+epoch)
    gen=torch.Generator(device=device).manual_seed(6000+T.SEED+epoch)
    sigma=torch.as_tensor(cache.motion_scales(),device=device)
    h=hashlib.sha256()
    chain_count=0
    ordinary_count=0
    carried=0
    traces=[]
    for b,(blocks,ordinary,recurse) in enumerate(cache.plans(epoch,group),1):
        if force is not None:recurse[:]=force
        h.update(blocks.astype('<i8').tobytes())
        h.update(ordinary.tobytes())
        n=blocks.size
        ordinary_count+=int(ordinary.sum())
        valid_count=int(cache.valid[blocks.reshape(-1,1)+np.arange(8)].sum())
        counts += [n*48,valid_count]
        jitter=T.jitter_parameters(jitter_rng)
        delta=torch.randn((n,6),device=device,generator=gen)*sigma
        delta *= (torch.rand((n,1),device=device,generator=gen)<.5)
        delta *= torch.as_tensor(ordinary.reshape(n,1),device=device)
        for param in opt.param_groups:param['lr']=T.lr_at(steps,321)
        opt.zero_grad(set_to_none=True)
        carry=None
        for k,ids in enumerate(blocks):
            rgb,rev,q,prior,future,mask=cache.pack(ids,device)
            obs=m.state_normalized(q)
            anchor,y=T.normalize_supervision(m,prior,future,delta[k*8:k*8+len(ids)])
            if k in (1,2):
                use=(~ordinary[k,:4]) & recurse
                chain_count+=int((~ordinary[k,:4]).sum())
                carried+=int(use.sum())
                where=torch.as_tensor(use[:,None],device=device)
                assert not carry.requires_grad
                anchor[:4]=torch.where(where,carry,anchor[:4])
            if smoke:
                if k==0:
                    for i in range(2):
                        assert ids[i] in cache.first
                        assert torch.equal(prior[i],q[i])
                        j=cache.first[ids[i]]
                        assert np.array_equal(rgb[rev[i,:7]].cpu().numpy(),cache.extra[j])
                        assert np.array_equal(rgb[rev[i,7]].cpu().numpy(),cache.images[ids[i]])
                if k in (1,2):
                    for i in range(4):
                        if not ordinary[k,i]:
                            assert ids[i]==blocks[k-1,i]+8
                            if use[i]: assert torch.equal(anchor[i],carry[i])
                assert np.array_equal(future.cpu().numpy(),cache.command[ids[:,None]+np.arange(8)])
                assert np.array_equal(mask.cpu().numpy(),cache.valid[ids[:,None]+np.arange(8)])
            with T.precision(device):
                pred=m(rgb,rev,obs,anchor.contiguous(),jitter)
            # Own the carried tensor independently of graph scratch buffers.
            carry=pred[:4,-1,:6].detach().clone()
            if smoke:traces.append(pred.detach().float().cpu().clone())
            arm,jaw=T.loss_sums(pred,y,mask)
            (arm/(n*48)+jaw/max(1,valid_count)).backward()
            with torch.no_grad():
                err=(m.denormalize(pred)-future).abs()
                sums+=torch.stack([arm,jaw,err[:,:,:6].sum(),(err[:,:,6]*mask).sum()])
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        if smoke:
            grads=[float(next(e.parameters()).grad.norm()) for e in m.encoders]
            assert min(grads)>0 and float(norm)>0
        opt.step()
        T.ema_step(ema,m)
        steps+=1
        if smoke:
            return torch.cat(traces),dict(n=n,carried=carried,grad=float(norm),rgb_grads=grads,valid=valid_count,rows_sha=h.hexdigest())
        if b==1 or b%40==0 or b==321:
            json_write(out/'status.json',dict(stage='training',at=stamp(),group=group,epoch=epoch,batch=b,steps=steps,seconds=round(monotonic()-start,2)))
    arm,jaw,mae,gm=sums.cpu().tolist()
    assert counts[0]==10243*48 and b==321 and math.isfinite(arm+jaw)
    return dict(arm=arm/int(counts[0]),gripper=jaw/int(counts[1]),joint_mae_deg=math.degrees(mae/int(counts[0])),
                gripper_mae_mm=gm/int(counts[1]),ordinary=ordinary_count,windows=10243,chain_transitions=chain_count,
                carried=carried,probability=probability(group,epoch),rows_sha=h.hexdigest(),seconds=round(monotonic()-start,3)),steps

def plan_for(root,cache,weights,group):
    return dict(group=group,epochs=50,updates=16050,batch=32,micro=8,seed=T.SEED,
                cache=cache.signature,mid_sha=cache.sig,middle_candidates=len(cache.middle),
                trainer=T.file_hash(Path(__file__)),assets={k:T.file_hash(root/'code'/k) for k in ('train.py','model.py','train_graph_resume.py')},
                v3=T.file_hash(root/'preflight.json'),imagenet=T.file_hash(weights),
                optimizer='AdamW',lr=T.LR,weight_decay=1e-4,warmup=500,schedule=100,ema=T.EMA_DECAY,
                jitter='v2 shared within batch',state='clean',chain_ip=False,ordinary_ip=.5,
                anchor='first feedback, expert or detached previous prediction within chains',
                chain_lengths='two starts up to 3, two middle x3, remainder ordinary',
                recursive_prob=[probability(group,e) for e in range(1,51)])

def make(cache,weights,device):
    torch.manual_seed(T.SEED)
    return I1Policy(cache.metadata,weights=weights).to(device=device,memory_format=torch.channels_last)

def run(root,group,device,graph):
    cache=Dataset(root/'cache')
    pre=json.loads((root/'preflight.json').read_bytes())
    assert pre['index_verified'] and all(cache.signature[k]==v for k,v in pre['cache_sha256'].items() if k in cache.signature)
    weights=Path(torch.hub.get_dir())/'checkpoints/resnet18-f37072fd.pth'
    plan=plan_for(root,cache,weights,group)
    assert plan['imagenet']=='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
    def fresh():
        m=make(cache,weights,device)
        return m,T.make_optimizer(m,device),deepcopy(m).eval().requires_grad_(False)
    if group=='smoke':
        probe=root/'smoke'
        probe.mkdir(exist_ok=True)
        m,opt,ema=fresh()
        T.smoke(m,cache,device,probe,8)
        del m,opt,ema
        traces={}
        summary={}
        for name,g,recursive in [('B','B',False),('C0','C',False),('C','C',True)]:
            m,opt,ema=fresh()
            x,rec=train_pass(m,cache,device,20,g,opt,ema,probe,0,True,recursive)
            traces[name]=x
            summary[name]=rec
            del m,opt,ema
        assert torch.equal(traces['B'],traces['C0'])
        assert torch.equal(traces['B'][:8],traces['C'][:8])
        diff=(traces['B']-traces['C']).abs()
        assert diff[8:,: ,:6].max()>0 and float(diff[:,:,6].max())==0.
        assert torch.isfinite(diff).all()
        if graph:
            import train_graph_resume as graphkit
            capture=graphkit.install(T)
            m,opt,ema=fresh()
            capture(m,cache,cache.starts['train'][:8],device)
            y,rec=train_pass(m,cache,device,20,'C',opt,ema,probe,0,True,True)
            torch.testing.assert_close(y,traces['C'],rtol=2e-4,atol=2e-5)
            summary['C_graph']=rec
            summary['graph_max_abs_diff']=float((y-traces['C']).abs().max())
        summary.update(stage='passed',at=stamp(),device=str(device),trainer=plan['trainer'],preflight_sha256=plan['v3'],
                       middle_candidates=len(cache.middle),same_first=True,zero_recursion_equal=True,detached=True,
                       jaw_anchor_change=float(diff[:,:,6].max()),arm_anchor_change=float(diff[:,:,:6].max()),
                       peak_mib=round(torch.cuda.max_memory_allocated()/2**20,2) if device.type=='cuda' else 0)
        json_write(root/'smoke_pass.json',summary)
        print(json.dumps(summary),flush=True)
        return
    smoke=json.loads((root/'smoke_pass.json').read_bytes())
    assert smoke['stage']=='passed' and smoke['trainer']==plan['trainer'] and smoke['preflight_sha256']==plan['v3']
    if group=='C':
        b=json.loads((root/'B/status.json').read_bytes())
        assert b['stage']=='complete' and b['steps']==16050
        b_history=json.loads((root/'B/history.json').read_bytes())
    out=root/group
    if (out/'protocol.json').exists():assert plan==json.loads((out/'protocol.json').read_bytes())
    else:json_write(out/'protocol.json',plan)
    m,opt,ema=fresh()
    steps,history=0,[]
    if (out/'latest.pt').is_file():
        saved=torch.load(out/'latest.pt',weights_only=True,map_location='cpu')
        assert saved['protocol']==plan
        m.load_state_dict(saved['model'])
        ema.load_state_dict(saved['ema'])
        opt.load_state_dict(saved['optimizer'])
        steps,history=saved['steps'],saved['history']
        assert steps==321*len(history)
        del saved
    if graph:
        import train_graph_resume as graphkit
        graphkit.install(T)(m,cache,cache.starts['train'][:8],device)
    for epoch in range(len(history)+1,51):
        train,steps=train_pass(m,cache,device,epoch,group,opt,ema,out,steps)
        val,_=T.run_epoch(ema,cache,'val',epoch,32,8,device)
        assert steps==epoch*321
        if group=='C':assert b_history[epoch-1]['train']['rows_sha']==train['rows_sha']
        row=dict(epoch=epoch,steps=steps,train=train,val=val)
        history.append(row)
        params=dict(epoch=epoch,steps=steps,ema=ema.state_dict(),protocol=plan,score=val['score'])
        if epoch%5==0:
            checkpoint_write(out/f'ema_{epoch:03d}.pt',params)
        if min(x['val']['score'] for x in history)==val['score']:
            checkpoint_write(out/'best_validation_loss.pt',params)
        checkpoint_write(out/'latest.pt',dict(params,model=m.state_dict(),optimizer=opt.state_dict(),history=history))
        json_write(out/'history.json',history)
        note=dict(stage='epoch_complete',group=group,at=stamp(),**row)
        json_write(out/'status.json',note)
        print(json.dumps(note),flush=True)
    final=dict(stage='complete',group=group,at=stamp(),steps=steps,epochs=len(history),
               ema_sha256={p.name:T.file_hash(p) for p in sorted(out.glob('ema_*.pt'))})
    assert len(final['ema_sha256'])==10 and steps==16050
    json_write(out/'status.json',final)
    print(json.dumps(final),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    p.add_argument('group',choices=['smoke','B','C'])
    p.add_argument('--device',default='cuda')
    p.add_argument('--eager',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    device=torch.device(args.device)
    if device.type=='cuda':torch.cuda.set_device(0)
    run(args.run,args.group,device,device.type=='cuda' and not args.eager)
