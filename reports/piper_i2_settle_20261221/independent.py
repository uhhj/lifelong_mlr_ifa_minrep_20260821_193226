"""Independent evaluation after freezing selection. No model updates."""
from compare_val import selected,score
from stress_seq import *
from motor_fit import review_set,assess
from i2_landmarks import summary
from bridge_data import build
from bulk import Batched,compute,FrozenJaw
def run():
    seed(921);audit();model=selected()
    sp='test'
    if not (D/'frozen_test.json').exists():
        compute(sp,Batched(),FrozenJaw())
    if not (D/'samples_test.json').exists():
        a,b=summary(sp);save('anchors_test_private.json',a);save('anchors_test.json',b);log(b)
        build(sp)
    q=assess(module(),review_set(sp))
    save('isolated_test.json',q);log('side',q['side'],'loss',q['recall'],q['count'],q['fp'])
    for mode in [False,True]:
        prefix='vary_'if mode else 'sequences_'
        if not (D/(prefix+sp+'.json')).exists():
            create(sp,mode)
    score(sp,model,'selected')
    audit();log('PASS',torch.cuda.max_memory_reserved()//2**20)
if __name__=='__main__':run()
