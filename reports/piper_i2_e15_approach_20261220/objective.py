"""Six-axis specialization of the original GMM. The E15 latent is not updated."""
from windows import *
# Same number of optimizer steps and batch size for every arm. Training-only sampling.
RUNS={'ten':(10,.34,True),'plain':(50,.0,False),'fifty':(50,.34,True),'strong':(50,.48,True)}
STEPS=2400
INTERVAL=120
def order(b,subset,aug,count=STEPS):
    a,v,o,l,t=b.pool(subset)
    gen=torch.Generator().manual_seed(42)
    def choose(pool,size):
        return pool[torch.randint(len(pool),(count,size),generator=gen).cuda()]
    # Pairs match a perturbed approach with a visually similar post-drop frame.
    x=choose(v,40)
    parts=[choose(a,24), x if aug else b.nat[x], b.partner[x[:,:16]],choose(o,24),choose(l,12),choose(t,12)]
    rows=torch.cat(parts,1)
    assert rows.shape==(count,128) and int(b.group[rows].max())<subset
    assert aug or not b.kind[rows].any()
    return rows

def loss(net,b,labels,ix,paired):
    z=b.z[ix]
    target=labels[ix]
    mu,sd,logits=net.forward_fn(z)
    mu=mu[:,:,:6];sd=sd[:,:,:6]
    vec=mu*b.u
    err=vec-target[:,None]
    j=b.j[ix]
    dx=err@j.transpose(1,2)
    def smooth(e):return (1.+e.square()).sqrt()-1.
    arm=smooth(err*57.29578).mean(-1)
    wrist=smooth(err[:,:,3::2]*57.29578).mean(-1)
    xz=smooth(dx[:,:,:3]*.2).mean(-1)
    orient=smooth(dx[:,:,3:]*40.).mean(-1)
    cost=arm+.85*wrist+1.8*xz+.48*orient
    mode=logits.argmax(-1)
    selected=modal(vec,logits)
    hard=cost.gather(1,mode[:,None]).squeeze(1)
    dist=F.softmax(logits/.7,dim=-1)
    soft=(dist*cost).sum(-1)
    valid=b.valid[ix]
    # Supervise familiar mode responsibilities on good examples. On pose
    # perturbations use the non-perturbed source to avoid copying phase flips.
    p=F.softmax(b.blog[b.nat[ix]],-1)
    kl=F.kl_div(F.log_softmax(logits,-1),p,reduction='none').sum(-1)
    peer=F.softmax(b.blog[ix],-1)
    preserve=((mu-b.bmean[ix]).square().mean(-1)*peer).sum(-1)
    # Original mixture likelihood on the six target dimensions.
    dev=(target[:,None]/b.u-mu)/sd
    density=(-.5*dev.square()-sd.log()-.9189385332).sum(-1)
    nll=-torch.logsumexp(F.log_softmax(logits,dim=-1)+density,-1)
    # Pair the sign and magnitude of the predicted Z difference to the
    # difference in the two supervised motions.
    step=(j@selected[:,:,None])[:,:3,0]
    desired=(j@target[:,:,None])[:,:3,0]
    diff=lambda x:x[64:80]-x[24:40]
    pair=smooth((diff(step)-diff(desired))/5.).mean()
    geo=((.60*hard+.40*soft)*torch.where(valid,1.0,1.25)).mean()
    anchor=(torch.where(valid,.13,.72)*kl+torch.where(valid,0.,7.)*preserve).mean()
    total=geo+anchor+.010*nll.mean()+(.32 if paired else .0)*pair
    return total,torch.stack([total.detach(),geo.detach(),anchor.detach(),pair.detach(),nll.mean().detach()])

def make(base,rate=.00010):
    head=copy.deepcopy(base).requires_grad_(True).train()
    opt=torch.optim.AdamW(head.parameters(),lr=rate,weight_decay=.01,fused=True)
    return head,opt

def smoke(net,tr,va):
    head,opt=make(net.policy_head)
    start=evaluate(net.policy_head,va)
    logs=[]
    initial=copy.deepcopy(head.state_dict())
    for k,(name,(subset,strength,aug))in enumerate(RUNS.items()):
        ids=order(tr,subset,aug,2)
        target=tr.labels(strength)
        for idx in ids:
            opt.zero_grad(set_to_none=True)
            value,stats=loss(head,tr,target,idx,aug)
            value.backward()
            grad=nn.utils.clip_grad_norm_(head.parameters(),10.,error_if_nonfinite=True)
            assert torch.isfinite(stats).all()
            opt.step()
            logs.append([name,stats.tolist(),grad.item()])
    assert not any(p.grad is not None for p in net.parameters())
    assert all(torch.isfinite(v).all()for v in head.parameters())
    assert not torch.equal(head.mean_layer.weight,initial['mean_layer.weight'])
    assert torch.equal(head.mean_layer.weight[6::7],net.policy_head.mean_layer.weight[6::7]) or not head.mean_layer.weight.grad[6::7].any()
    assert unchanged()
    result=dict(samples=logs,baseline=start,pretrained=FROZEN,train_rows=tr.n,
                val_rows=va.n,head_dim=sum(p.numel()for p in head.parameters()),peak_mib=torch.cuda.max_memory_reserved()/1048576)
    save('smoke.json',result)
    print('smoke ok',result,flush=True)
if __name__=='__main__':
    setup()
    net=decoder()
    smoke(net,Bank('train',net.policy_head),Bank('val',net.policy_head))
