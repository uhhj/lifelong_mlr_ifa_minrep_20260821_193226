"""Action-conditioned learned scores for open approach and proposed close.
The original parent always supplies its proposal. No hand-coded fit threshold or wait is used.
"""
from recovery41 import *
from proposal41 import best,loadnet
from seal41 import manifest
def config():
    spec=best()
    spec['closing']=get('side_select')['best']['key']
    return spec
class Conditional(Front):
    def __init__(self,prior,spec,nets):
        super().__init__(prior,spec,nets)
        self.scores=(nets['close'],self.ctx,self.ctx)
    def propose(self,h,b,axes,code,stage):
        self.ctx=self.scores[code]
        return super().propose(h,b,axes,code,stage)
class Branch(Recovery):
    def __init__(self,core):
        spec=config()
        super().__init__(core,spec)
        nets=dict(arm=self.mix.arm,recovery=self.mix.ctx,calibration=self.mix.intent.net,close=loadnet(spec['closing']))
        self.mix=Conditional(core.router.net,spec,nets)
def signature():
    orig=get('selection')
    a=manifest()
    assert all(orig[k]==v for k,v in a.items())and audit()==orig['base']
    fields=[config()['closing']+'.pt','branch41.py','branchpass41.py','side41.py','robust41.py']
    delta={k:sha(D/k)for k in fields}
    payload=dict(**orig['files'],**delta)
    code=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    return dict(parent=orig['private_bundle'],config=config(),files=payload,private_bundle=code,
          training='same 50 training episodes plus pose and camera perturbations',
          selection='side score from the same validation fold. Post-selection field stress variant, no fresh blind test for this variant.')
def seal():
    from datetime import datetime,timezone
    info=signature()
    assert not (D/'branch_manifest.json').exists()
    save('branch_manifest',dict(**info,utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds')))
    emit('SEALED',info['private_bundle'],info['config'])
if __name__=='__main__':seal()
