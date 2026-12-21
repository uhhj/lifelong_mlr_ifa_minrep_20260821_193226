"""Local fitting. Neither field observations nor the test split is loaded by this file."""
from dataset import *
from head35 import Adapter,F
import copy
STEPS=(250,500,1000,1600)
MODES=['motion','scene','fusion']
RUNS=[(n,m,r) for m,name in enumerate(MODES)for r,n in enumerate([name,name+'_slow'])]
def table(a,slow,seed):
    rng=np.random.default_rng(seed)
    y=a['rel'];x=a['features'];pr=a['progress'];valid=a['mask']
    peak=a['proxy'][:,4];remaining=peak-pr
    # Offset zero is the intent label, not the later crossing of 50 mm.
    # The projected endpoint is used to weight training labels only.
    groups=[]
    def add(mask,label,kind,weight,nrep=1):
        ii=np.flatnonzero(mask&valid)
        assert len(ii)>0
        target=np.broadcast_to(label,(len(x),))[ii];wt=np.broadcast_to(weight,(len(x),))[ii].astype(float)
        for _ in range(nrep):
            sel=x[ii].copy();disp=pr[ii].copy()
            if kind!='real':
                # Causal slow/standing variants. Do not inject a release from later jaw states.
                factor=rng.choice([0.,.06,.13,.23,.4,.65],size=len(ii)) if 'slow'in kind else np.ones(len(ii))
                sel[:,3:15]*=factor[:,None]
                w=rng.uniform(8.4,15.5,len(ii))if kind!='empty' else rng.uniform(1.,4.,len(ii))
                sel[:,15:23]=w[:,None]+rng.normal(0,.11,(len(ii),8))
            if kind=='partial_slow':
                # Decrease relative motion at incompletely pulled frames, retaining local appearance.
                pass
            groups.append((np.c_[sel,disp,a['proxy'][ii,0]].astype('f'),target.astype('f'),wt.astype('f'),ii))
    near=a['hold']&(y>=-8)&(y<=2)
    positive=a['hold']&(y>=0)&(y<=2)
    # If a cropped gap covers the event, keep that episode's valid negatives and transfer data.
    add(a['hold']&(y<-8),0,'real',.16)
    add(a['hold']&(y>=-8)&(y<=-2),0,'real',.80)
    add(a['hold']&(y==-1),.24,'real',.50)
    # Positive evidence remains at/before actual opening, or the narrow history is substituted.
    add(positive&((x[:,22]-x[:,15])<=1.),1,'real',1.18)
    add(near&(y>=0),1,'narrow',.78,2)
    add(near&(y<=-3),0,'narrow',.36)
    add(a['hold']&(y<=-6)&(remaining>22),0,'partial_slow',.08,2)
    add(a['hold']&(y<=-3)&(remaining>12)&(remaining<=28),0,'partial_slow',.50,2)
    add(a['hold']&(y<=-3)&(pr>10),0,'empty',.13)
    add(a['hold']&(y>=0)&(y<=2),1,'slow',.54,3)
    if slow:
        add(a['hold']&(y>=-6)&(y<0)&(remaining<7.),.83,'slow',.48,2)
        add(a['hold']&(y>=-8)&(remaining>18.),0,'partial_slow',.42)
    # Detachment labels use the demonstration opening response. They cannot be queried at inference.
    to_exit=a['proxy'][:,1]
    use=(y>=0)&(to_exit<=11)&(a['until']<0)&a['arm_valid']
    b=np.flatnonzero(use)
    needed=a['target'][b].copy()
    dist=np.exp(-.5*(to_exit[b]/5.)**2)
    # Real motion labels, including human examples with delayed jaw response.
    relx=np.c_[x[b],pr[b],a['proxy'][b,0]]
    advance=(to_exit[b]>=0).astype('f')
    data=[(relx,advance,needed,np.c_[.6+dist,(to_exit[b]<2)*1.])]
    for idx in range(2):
        q=b[to_exit[b]<0]
        # Pair a delayed gripper with progressively slower recorded arm movement.
        u=x[q].copy()
        gain=rng.choice([0.,0.,0.,.06,.12,.25],len(q))
        u[:,3:15]*=gain[:,None]
        w=rng.uniform(7.6,16.,len(q))
        u[:,15:23]=w[:,None]+rng.normal(0.,.07,(len(q),8))
        d=a['target'][q]*gain[:,None]
        data.append((np.c_[u,pr[q],w],np.zeros(len(q)),d,np.ones((len(q),2))))
    # Independent evidence of already opening at a slowed arm speed.
    q=b[to_exit[b]>=0]
    u=x[q].copy();u[:,3:15]*=rng.uniform(0,.25,len(q))[:,None]
    u[:,15:23]=rng.uniform(44.,56.,(len(q),1))+rng.normal(0.,.14,(len(q),8))
    data.append((np.c_[u,pr[q],rng.uniform(8.,16.,len(q))],np.ones(len(q)),a['target'][q],np.c_[np.ones(len(q)),np.zeros(len(q))]))
    def cat(d):return [np.concatenate(cols)for cols in zip(*d)]
    rows,target,wt,ids=cat(groups)
    assert len(np.unique(a['ep'][ids]))==50 and len(np.unique(a['ep'][b]))==50
    ar,mv,delta,wt2=cat(data)
    assert np.isfinite(rows).all() and np.isfinite(ar).all() and np.isfinite(delta).all()
    return dict(intent=np.c_[rows,target,wt],exit=np.c_[ar,mv,delta,wt2],ids=ids,b=b)
def stage(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
def run(name,mode,slow,smoke=False):
    init(1351)
    assert read(D/'index.json')['station']==station()
    a=data('train');ds=table(a,slow,359)
    u=stage(ds['intent']);v=stage(ds['exit'])
    ft=stage(a['features'][a['hold']&a['mask'],23:])
    net=Adapter(mode,ft.mean(0).cpu(),(ft.std(0)+.001).cpu()).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.0024,weight_decay=.018)
    steps=[12]if smoke else STEPS
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps[-1],eta_min=.00015)
    log=dict(name=name,mode=mode,slow=slow,seed=1351,training_episodes=50,intent_count=len(u),exit_count=len(v),
         source_count=[len(np.unique(ds['ids'])),len(ds['b'])],parameters=sum(p.numel()for p in net.parameters()),points=[])
    wt=(u[:,-1]/u[:,-1].sum()).double()
    i=torch.multinomial(wt,steps[-1]*224,replacement=True).view(-1,224)
    z=torch.randint(0,len(v),(steps[-1],224),device='cuda')
    before=copy.deepcopy(net.state_dict())
    tab=stage([2.0,3.0,2.5,2.5,2.5,2.5])
    ss=time.time();losses=[]
    for j in range(1,steps[-1]+1):
        b=u[i[j-1]];c=v[z[j-1]]
        x=torch.cat([b[:,:133],c[:,:133]],0)
        # Sensor noise, coordinate variation and occasional missing visual features are training only.
        y=x[:,:131].clone()
        y[:,:3]+=torch.randn_like(y[:,:3])*2.5
        y[:,3:15]+=torch.randn_like(y[:,3:15])*.23
        y[:,15:23]+=torch.randn_like(y[:,15:23])*.14
        y[:,23:95]+=torch.randn_like(y[:,23:24])*5.5
        y[:,23:]+=torch.randn_like(y[:,23:])*net.scale*.07
        keep=torch.rand(len(y),1,device='cuda')>.22
        y[:,23:]=torch.where(keep,y[:,23:],net.center)
        out=net(y,x[:,131]+torch.randn_like(x[:,131])*2.7,x[:,132]+torch.randn_like(x[:,132])*.6)
        intent=F.binary_cross_entropy_with_logits(out[:224,0],b[:,-2])
        exit=(F.binary_cross_entropy_with_logits(out[224:,1],c[:,133],reduction='none')*c[:,-2]).mean()
        motion=(F.smooth_l1_loss(out[224:,2:]/tab,c[:,134:140]/tab,reduction='none')*c[:,[-1]]).mean()
        loss=intent+exit+2.*motion
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
        opt.step();sched.step()
        losses.append(torch.stack([loss,intent,exit,motion]).detach())
        if j in steps:
            q=torch.stack(losses);assert torch.isfinite(q).all()
            path=D/(name+'_%04d.pt'%j)
            chk={k:v.detach().cpu()for k,v in net.state_dict().items()}
            assert any(not torch.equal(s,net.state_dict()[k])for k,s in before.items())
            torch.save(dict(mode=mode,net=chk,step=j,source=read(D/'samples_train.json')['digest'],parents=read(D/'index.json')['parents']),path)
            stat=dict(step=j,loss=q[-100:].mean(0).cpu().tolist(),initial=q[:10].mean(0).cpu().tolist(),sha=sha(path))
            log['points'].append(stat)
            print(name,j,np.round(stat['loss'],5),flush=True)
    log.update(peak_mib=torch.cuda.max_memory_reserved()/1048576,wall_s=time.time()-ss)
    save('fit_'+name,log)
def main():
    if 'smoke'in sys.argv:run('smoke',2,True,True)
    else:
        assert read(D/'fit_smoke.json')['points'][0]['step']==12
        for name,mode,slow in RUNS:run(name,mode,slow)
    print('PASS',stamp(),flush=True)
if __name__=='__main__':main()