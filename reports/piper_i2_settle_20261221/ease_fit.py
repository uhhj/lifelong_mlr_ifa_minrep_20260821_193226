"""Supervised local-motion calibration. Parent predictions, gripper and phase networks are frozen."""
from revised_field import *
from motor_fit import review_set,met
class Dynamic(nn.Module):
    def __init__(self):
        super().__init__()
        self.l=nn.Sequential(nn.Linear(21,40),nn.SiLU(),nn.Linear(40,18))
        nn.init.zeros_(self.l[-1].weight)
        nn.init.ones_(self.l[-1].bias)
    def forward(self,g,v):
        # The local step profile uses eight observed widths, local velocity and contact motion.
        h=torch.cat([g[:,12:21],g[:,33:41],g[:,41:45]],1)
        scale=self.l(torch.asinh(h)).view(-1,3,6)
        return torch.stack([v[:,0]*scale[:,0],v[:,1]*scale[:,1],v[:,2],v[:,3]*scale[:,2],v[:,4]],1)
class Calibrated(nn.Module):
    def __init__(self,m,a):
        super().__init__();self.m=m;self.a=a
    def forward(self,g,s,c):
        z,v,k=self.m(g,s,c)
        return z,self.a(g,v),k
def calibrated():
    m=revised()
    info=read(D/'ease_fit.json');assert sha(D/'ease.pt')==info['sha']
    ck=load(D/'ease.pt')
    assert sha(D/'revision.json')==ck['parent']
    a=Dynamic();a.load_state_dict(ck['params'])
    m.m=Calibrated(m.m,a.requires_grad_(False).cuda())
    return m.eval()
@torch.no_grad()
def dataset(sp):
    db=review_set(sp);b=frozen(sp);a=examples(sp)
    roots=read(D/('anchors_'+sp+'_private.json'))
    turn=torch.tensor([r['turn'] if r else -1 for r in roots])[b['ep']]-b['j']
    used=((db['cls']==SEAT)|(db['cls']==TAKE)|(db['cls']==EMPTY))
    idx=torch.where(used)[0]
    y=db['truth'][idx].clone()
    c=db['cls'][idx]
    g=db['g'][idx]
    weight=db['weights'][idx]
    v=module()(g,db['sem'][db['ids'][idx]],db['con'][idx])[1]
    ahead=turn[db['ids'][idx]]
    take=c==TAKE;seat=c==SEAT
    # Only the training target uses the observed later pull. No elapsed time in the model.
    # A small initiation cue ramps with demonstrated pull onset and handover remains learned.
    gain=torch.ones_like(y)
    gain[take,1]=.15+.67*torch.sigmoid((-ahead[take].float()-.65)/1.15)
    gain[take,0]=.35
    gain[take,2]=.24
    gain[take,3:]=.40
    gain[seat,0]=.82
    gain[seat,2]=.28
    gain[seat,3:]=.48
    gain[c==EMPTY]=0.
    # Use the parent as the main reference for local alignment. Include observed pull variation.
    z=v[torch.arange(len(c)),c]
    ref=z.clone()
    ref[take,1]=.78*z[take,1]+.22*y[take,1]
    target=ref*gain
    assert torch.isfinite(v).all()and torch.isfinite(target).all()
    return dict(g=g,c=c,weight=weight,v=v,target=target,ref=z,gain=gain,src=db['src'][idx],ahead=ahead)
def loss(m,d,j):
    g=d['g'][j].clone()
    g+=torch.randn_like(g)*.025
    y=m(g,d['v'][j])[torch.arange(len(j)),d['c'][j]]
    u=d['target'][j]
    err=F.smooth_l1_loss(y,u,beta=.1,reduction='none')
    weights=err.new_tensor([1.2,1.8,1.5,.6,.6,.6])
    # Weight early contact and residual drift even when the expert's nominal step is tiny.
    val=(err*weights).mean(1)
    extra=(y-d['gain'][j]*d['ref'][j]).square().mean(1)
    return (val+.085*extra).mean()+.04*val.topk(12).values.mean()
@torch.no_grad()
def assess_motion(m,d):
    y=m(d['g'],d['v'])[torch.arange(len(d['c'])),d['c']]
    a,b,c=d['c']==SEAT,d['c']==TAKE,d['c']==EMPTY
    late=b&(d['ahead']<=0)
    early=b&(d['ahead']>0)
    ans={}
    for key,j in [('seat',a),('first',early),('onset',late),('lost',c)]:
        err=(y-d['target'])[j].abs()
        ans[key]=dict(n=int(j.sum()),mae=met(err.mean()),peak=met(err.max()),
           move=y[j,:3].mean(0).tolist(),prior=d['ref'][j,:3].mean(0).tolist())
    ans['score']=met(sum(v['mae']+.05*v['peak'] for v in ans.values()))
    return ans
def train(smoke=False):
    seed(608,False);audit()
    tr=dataset('train');va=dataset('val')
    m=Dynamic()
    total=12 if smoke else 1215
    sample=torch.multinomial(tr['weight'],256*total,replacement=True).view(total,256)
    opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.002)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.005,total_steps=total,pct_start=.15,final_div_factor=45.)
    best=None
    for k,ii in enumerate(sample,1):
        opt.zero_grad(set_to_none=True);v=loss(m,tr,ii);v.backward()
        nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True)
        opt.step();sch.step()
        if k%81==0 or k==total:
            s=assess_motion(m,va)
            if not best or s['score']<best['val']['score']:
                best=dict(step=k,batch_loss=met(v.detach()),val=s)
                params=copy.deepcopy(m.state_dict())
    log('fit',total,best)
    if smoke:return
    h=pack('ease.pt',dict(params=params,step=best['step'],parent=sha(D/'revision.json')))
    save('ease_fit.json',dict(sha=h,seed=608,updates=total,batch=256,choice=best))
def evaluate():
    seed(608)
    m=calibrated();out=[]
    for sp in ('val','test'):
        a,z=demo_scores(sp,m);save('ease_chrono_'+sp+'.json',a)
        log(sp,a['changes'],a['unchanged'],a['phases']['onset']['new'])
    for i in range(5):
        b=field(i);u=one(i,b,m,'ease_')
        out.append(u);save('ease_fixed.json',out)
        z=decisions(i,'ease_')['model'];z0=decisions(i,'r_')['model']
        assert all(torch.equal(z[k],z0[k])for k in ['code','before','route','prob','weight','raw'])
        s=u['summary']['contact'];log(i,s['stat']['closing']['mean'],s['stat'].get('load',{}).get('mean'),s['strong'])
    audit();log('PASS')
if __name__=='__main__':
    if 'replay' not in sys.argv:
        train(True);train(False)
    evaluate()
