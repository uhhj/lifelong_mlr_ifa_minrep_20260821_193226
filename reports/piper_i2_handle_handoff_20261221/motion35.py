"""One-step release motion learned separately on the frozen 50 training episodes."""
from paired_path import *
from path35 import nn,F,nice
class Motion(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base.eval()
        self.readout=nn.Sequential(nn.Linear(29,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,6))
    def row(self,x,origin,p):
        w=x[:,15:23]
        return torch.cat([x[:,3:15]/7.,(w-12.)/12.,(w[:,7:8]-origin[:,None])/6.,
                          (w[:,7:8]-w[:,0:1])/8.,torch.tanh(p[:,1:2]/4.),p[:,2:]/2.],1)
    def forward(self,x,progress,origin):
        z=self.base(x,progress,origin)
        return torch.cat([z[:,:2],self.readout(self.row(x,origin,z))],1)
def observations(a,model,sim=False):
    k=np.flatnonzero(a['arm_valid']&(a['rel']>=-3)&(a['proxy'][:,1]<=0)&(a['until']<0))
    j=a['idx'][k];z=banks()
    assert not np.any(z['gap_after'][j])
    x=a['features'][k].copy()
    origin=a['proxy'][k,0].copy()
    span=a['progress'][k].copy()
    y=pose(z['state'][j+1,:6])-pose(z['state'][j,:6])
    if sim:
        rng=np.random.default_rng(121)
        # Unchanged sensed jaw during an attempted release, with various prior speeds.
        # The paired label is the observed pose in a delayed start, not a new actuator restriction.
        sd=rng.uniform(8.,16.,len(x))
        x[:,15:23]=sd[:,None]+rng.normal(0.,.10,(len(x),8))
        origin=sd.astype('f')
        y*=0.
    b=torch.tensor(x);o=torch.tensor(origin);p=torch.tensor(span)
    with torch.no_grad():
        r=model(b,p,o)
    return b,p,o,r,torch.tensor(y,dtype=torch.float32)
def judge_motion(a,net,teacher):
    x,p,o,orig,goal=observations(a,teacher)
    with torch.no_grad():
        y=net(x,p,o)
        assert torch.equal(y[:,:2],orig[:,:2])
        actual=nice((y[:,2:5]-goal[:,:3]).norm(dim=1).mean())
        rot=nice((y[:,5:]-goal[:,3:]).norm(dim=1).mean())
        x,p,o,orig,_=observations(a,teacher,True)
        t=net(x,p,o);assert torch.equal(t[:,:2],orig[:,:2])
        drift=nice(t[:,2:5].norm(dim=1).mean())
        x[:,3:15]=0.
        low=net(x,p,o);still=nice(low[:,2:5].norm(dim=1).mean())
    return dict(n=len(x),motion=actual,rotation=rot,lag=drift,static=still,
       cost=nice(actual+.4*rot+.9*drift+still))
def train_motion(tag,weight,trainset,val,teacher):
    init(1440)
    m=Motion(teacher)
    real=observations(trainset,teacher)
    lag=observations(trainset,teacher,True)
    x,p,o,b,y=real
    count=len(x)
    xx,pp,oo,bb,yy=lag
    static=xx.clone();static[:,3:15]=0.
    with torch.no_grad():
        after=teacher(static,pp,oo)
        d=torch.cat([m.row(x,o,b),m.row(xx,oo,bb),m.row(static,oo,after)]).cuda()
    goal=torch.cat([y,yy,yy]).cuda()
    w=torch.tensor([1.,weight,.35*weight],device='cuda').repeat_interleave(count)
    head=m.readout.cuda()
    opt=torch.optim.AdamW(head.parameters(),lr=.003,weight_decay=.015)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1000,eta_min=.00015)
    values=[]
    for i in range(1000):
        t=torch.randint(len(d),(192,),device='cuda')
        pred=head(d[t])
        loss=(F.smooth_l1_loss(pred,goal[t],beta=.30,reduction='none').mean(1)*w[t]).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();sched.step()
        values.append(loss.detach())
    assert torch.isfinite(torch.stack(values)).all()
    assert torch.unique(torch.tensor(trainset['ep'][(trainset['rel']>=-3)&(trainset['proxy'][:,1]<=0)&trainset['arm_valid']])).numel()==50
    net=torch.jit.script(m.cpu().eval())
    f=D/(tag+'.pt');net.save(str(f))
    z=judge_motion(val,torch.jit.load(str(f)).eval(),teacher)
    print(tag,z,flush=True)
    return dict(n=count,weight=weight,first=float(torch.stack(values[:25]).mean()),last=float(torch.stack(values[-25:]).mean()),
              step=1000,sha=sha(f),val=z)
def main():
    init()
    assert not (D/'motion_lock.json').exists()
    teacher=chosen('pair')
    a=data('train');v=data('val')
    score={'pair':dict(val=judge_motion(v,teacher,teacher),sha=read(D/'pair_lock.json')['sha'])}
    print('pair',score['pair']['val'],flush=True)
    for j,w in enumerate([.25,.75,1.5,3.]):
        key='move%d'%j;score[key]=train_motion(key,w,a,v,teacher)
    order=sorted(score,key=lambda k:(score[k]['val']['cost'],k))
    name=order[0]
    save('motion_board',dict(order=order,scores=score))
    print('selected',name)
    if name!='pair':
        save('motion_lock',dict(model=name,sha=score[name]['sha'],parent=score['pair']['sha'],validation=sha(D/'motion_board.json'),
            settings=read(D/'lock.json')['model'],utc=stamp(),uses='50 train 8 val; timing readouts frozen'))
        test=data('test')
        net=chosen('motion')
        save('motion_test',dict(parent=judge_motion(test,teacher,teacher),candidate=judge_motion(test,net,teacher)))
        for sp in ['val','test','train']:
            a=data(sp)
            assert np.array_equal(output(net,a)[:,:2],output(teacher,a)[:,:2])
    print('PASS')
if __name__=='__main__':main()