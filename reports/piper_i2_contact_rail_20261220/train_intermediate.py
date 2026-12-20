"""Validation of intermediate geometry with the same sampling and update count."""
import train_local as tl
from train_local import tw,tr,ta,Chart
from objective import *
from intermediate import *
class Transverse(tl.LocalData):
    def __init__(self,sp,base):
        tw.Wide.__init__(self,sp,base)
        self.change=None
        self.matrix={}
        self.report={}
        j=jacobian(self.q)[:,:3]
        for method in TUNING:
            r=calibrated(j,method)
            self.report[method]=evidence(j,method)
            self.matrix[method]=gpu(r.transpose(0,2,1)*U[None,:6,None]/U[None,None,:6]).float()
def prepare():
    tl.prepare()
    tr.FAMILY='intermediate'
    cfg=tr.PLANS['local']
    tr.PLANS={k:dict(cfg,mode=k)for k in EXPERIMENTS}
    extend()
    deps=tr.dependencies
    tr.dependencies=lambda:dict(deps(),**{n:sha(OUT/n)for n in ['intermediate.py','train_intermediate.py']})
    tr.Bank=Transverse
if __name__=='__main__':
    prepare()
    if sys.argv[1]=='smoke':
        tr.smoke()
        assert val('intermediate_plan')['train']==val('local_plan')['train']
    else:
        assert sys.argv[1]=='fit'
        tr.run()
