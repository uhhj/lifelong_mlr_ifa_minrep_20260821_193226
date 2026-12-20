"""Counterfactual contact loss near the transition, same starting weights and epochs."""
import train_intermediate as ti
import railset
from train_local import tw,tr,ta,Chart
from objective import *
from quality import audit as point_metrics
from transition_bank import POST,post_bank,post_z
from intermediate import *
class Transition(ti.Transverse):
    def __init__(self,sp,base):
        tw.Wide.__init__(self,sp,base)
        self.change=None
        self.matrix={}
        self.report={}
        j=jacobian(self.q)[:,:3]
        for method in ['aligned','levelled']:
            r=calibrated(j,method)
            self.report[method]=evidence(j,method)
            self.matrix[method]=gpu(r.transpose(0,2,1)*U[None,:6,None]/U[None,None,:6]).float()
    def draws(self,n):
        samples,seq=super().draws(n)
        pool=torch.as_tensor(np.flatnonzero(self.ty==POST))
        ids=pool[torch.randint(0,len(pool),(n,48),generator=torch.Generator().manual_seed(12988))]
        merged=torch.cat([samples,ids.cuda()],1)
        self.schedule.update(batch=merged.shape[1],unchanged_base=hash_arr(samples),samples=hash_arr(merged))
        self.schedule['pools'].append(('transition',len(pool),48))
        return merged,seq
def post_loss(head,b,ids,times,cfg):
    area,strong,keep=cfg[7:]
    value,terms=ti.tl.preserve(head,b,ids,times,cfg[:7])
    q=b.pose[ids]
    m,_,l=Chart(head,b,ids).forward_fn(b.z[ids])
    v=m[:,:,:6]*b.u
    dv=xyz(q[:,None]+v)-xyz(q)[:,None]
    e=h(dv*1.95).sum(2)+.27*dv.square().sum(2)
    w=(l.detach()/2.).softmax(1)
    energy=(e*w).sum(1)*.6+.2*e.mean(1)+.2*e.amax(1)
    lost=b.stage[ids]==FREE
    synthetic=b.src[ids]==POST
    stable=b.stage[ids]==EXIT
    y=b.before[ids]
    d=modal(m,l)[:,:6]*b.u
    preserve=h((d-y)*160.).mean(1)
    loss=value+(energy*(area*lost+strong*synthetic)+keep*preserve*stable).mean()
    return loss,torch.cat([loss.detach()[None],terms[1:]])
@torch.no_grad()
def score_post(net,b):
    report=ta.evaluate(net,b)
    idx=gpu(np.flatnonzero(b.ty==POST))
    motion=Chart(net,b,idx)
    m,_,l=motion.forward_fn(b.z[idx])
    d=modal(m,l)[:,:6]*b.u
    err=xyz(b.pose[idx]+d)-xyz(b.pose[idx])
    report['post']=point_metrics(numpy(err))
    return report
def objective(report):
    p=report['post']
    return score(report)+.38*p['norm']+.23*p['p90']+.71*p['strong']+.64*p['side']
def prepare():
    ti.prepare()
    tr.FAMILY='transition'
    cfg=tr.PLANS['aligned']
    tr.PLANS={k:dict(cfg,mode=m,loss=cfg['loss']+[a,d,q])for k,m,a,d,q in [
       ('settled','aligned',.065,.15,.82),('transit','aligned',.34,.93,1.63),
       ('cool','levelled',.17,.41,1.18),('quiet','aligned',.66,1.42,2.05)]}
    railset.cache_z=post_z
    railset.load_bank=post_bank
    deps=tr.dependencies
    tr.dependencies=lambda:dict(deps(),**{n:sha(OUT/n)for n in ['transition_bank.py','train_transition.py','post.json']})
    tr.Bank=Transition
    tr.compare=score_post
    tr.score=objective
    tr.compute=post_loss
    tr.fit.__defaults__=(post_loss,)
if __name__=='__main__':
    prepare()
    if sys.argv[1]=='smoke':
        tr.smoke()
        assert val('transition_plan')['train']['unchanged_base']==val('intermediate_plan')['train']['samples']
    else:
        assert sys.argv[1]=='fit'
        tr.run()
