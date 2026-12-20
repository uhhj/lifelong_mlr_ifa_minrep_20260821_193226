"""Second set of input coordinates with identical weight, sampling and score."""
import train_rail as train
from fine_input import POWER
from lineage import *
def prepare():
    original=copy.deepcopy(train.PLANS['original'])
    train.FAMILY='width'
    train.PLANS={k:dict(original,mode=k)for k in POWER}
    f=train.dependencies
    train.dependencies=lambda:dict(f(),**{n:sha(OUT/n)for n in ['fine_input.py','train_width.py']})
    assert val('fine')['station_ok']
    assert not set(train.PLANS)&set(val('scales_plan')['plans'])
if __name__=='__main__':
    prepare()
    if sys.argv[1]=='smoke':
        train.smoke()
        assert val('scales_plan')['train']==val('width_plan')['train']
        assert val('scales_plan')['before_score']==val('width_plan')['before_score']
    else:
        assert sys.argv[1]=='fit'
        train.run()
