"""Matched optimizer, training batches and budget. Never modify frozen files or start the console."""
from training_loss import *
import train_rail as tr
import gc
def cfg(lr=2.6e-5,layers=3,features='base',**updates):
    weights=dict(keep=4.8,seq=1.48,cmd=.34,x=.53,asym=.43,edge=1.43,push=.77,
                 side=1.02,empty=2.21,modes=.84)
    return dict(mode=features,lr=lr,layers=layers,loss=dict(weights,**updates))
FAMILIES={'control':{
    'restore':cfg(lr=2.2e-5,seq=.91,asym=.22),
    'tail':cfg(lr=3.3e-5,empty=4.2,modes=1.92,side=1.52,edge=2.85,seq=1.6),
    'motion':cfg(lr=3.8e-5,empty=2.66,seq=3.86,asym=.64,keep=5.6,cmd=.23,x=.83),
    'axial':cfg(lr=3.2e-5,seq=2.84,asym=.28,keep=5.1,push=2.31,empty=3.65,modes=1.4)}}
def prepare(family,plans,bank_cls=Context,fn=loss,deps=()):
    tr.FAMILY=family
    tr.PLANS=plans
    tr.OUT=DEST;tr.DIGEST=BASE_SHA
    # Route the archived loop's two manifest fields to this run's actual definitions.
    files={DEST/'quality.py':DEST/'training_loss.py', DEST/'encoding.json':FROZEN_DIR/'recent_encoding.json'}
    tr.sha=lambda p:sha(files.get(p,p))
    tr.savept=store_pt;tr.save=write;tr.val=result
    tr.clean=verify;tr.compare=report;tr.brief=brief;tr.score=score
    tr.compute=fn
    tr.fit.__defaults__=(fn,)
    def depends():
        return {n:sha(DEST/n)for n in ['origin.py','contexts.py','training_loss.py','fit_balance.py','indices.json',*deps]}
    tr.dependencies=depends
    cache=[]
    def build():
        if cache:return cache[0]
        begin()
        assert result('indices')['base']==BASE_SHA
        print('Building frozen features and aligned teacher',flush=True)
        source=source_model().policy_head
        train=bank_cls('train',source)
        valid=bank_cls('val',source)
        schedule=train.draws(tr.STEPS)
        cache.append((source,train,valid,schedule))
        print('Batch',train.schedule,'validation',len(valid.q),flush=True)
        return cache[0]
    tr.banks=build
    tr.INIT='aligned_1800'
    def init(base,config):
        net,params,opt=make(base,(1,1,1,1,config['layers'],config['lr']))
        assert all(torch.equal(p,base.state_dict()[k])for k,p in net.state_dict().items())
        return net,params,opt
    tr.blank=init
    def select(b,name):
        b.select_input(name)
        if cache and b is cache[0][1]:cache[0][2].select_input(name)
    bank_cls.select=select
    return tr
def train(family,plans,bank_cls=Context,fn=loss,deps=()):
    z=prepare(family,plans,bank_cls,fn,deps)
    if not (DEST/(family+'_plan.json')).is_file():
        z.smoke()
    assert verify() and result(family+'_plan')['baseline']==BASE_SHA
    if '--smoke-only' not in sys.argv:z.run()
if __name__=='__main__':
    which=sys.argv[1]
    train(which,FAMILIES[which])
