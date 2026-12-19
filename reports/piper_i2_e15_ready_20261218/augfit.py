"""Use exactly the original trainer. Only training feedback variants change."""
from augment import *
import optimize as trainer
def fit(s,key):
    pre=read(ROOT/'augment.json')
    original=trainer.split
    plan=Plan()
    def variants(sp):
        data,d=original(sp)
        if sp=='train':data=train_augmented(data,d,plan)
        return data,d
    config=trainer.configuration
    def setup(key):
        a=config(key)
        a['extra_training']={p:sha(ROOT/p)for p in ('augment.py','augment.json','augfit.py')}
        a['extra_training']['counts']=pre['count']
        return a
    trainer.split=variants
    trainer.Plan=lambda:plan
    trainer.configuration=setup
    trainer.run(s,key)
    result=read(ROOT/(key+'.json'))
    assert result['configuration']==setup(key)and result['updates']==2430
    assert digest(array(plan.I))==pre['index']
if __name__=='__main__':fit(Path(sys.argv[1]),sys.argv[2])
