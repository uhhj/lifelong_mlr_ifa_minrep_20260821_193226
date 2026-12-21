"""Complete independent replay for the action-conditioned candidate."""
import replay41 as player
from branch41 import Branch,signature
from engine41 import *
if __name__=='__main__':
    frozen=get('branch_manifest')
    assert all(frozen[k]==v for k,v in signature().items())
    with redirect_stdout(io.StringIO()):mdl=Branch(runner.load_policy(v.cfg))
    player.label='branch'
    if not args or 'smoke'in args:player.evaluate(mdl,1,True)
    for i in args or [2,5,7,8,6,9,11,12,1,3,4,10]:
        if i!='smoke':player.evaluate(mdl,int(i))
    emit('COMPLETE')
