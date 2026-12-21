"""Feed native eight-frame packets to the action-consistent version without ever connecting to a device."""
from engine41 import *
from sync41 import Synced,package
import replay41 as player
if __name__=='__main__':
    spec=get('sync_manifest')
    assert all(spec[k]==v for k,v in package().items())
    with redirect_stdout(io.StringIO()):mdl=Synced(runner.load_policy(v.cfg))
    player.label='sync'
    if not args or 'smoke'in args:player.evaluate(mdl,1,True)
    for i in args or [8,7,2,5,6,9,11,12,1,3,4,10]:
        if i!='smoke':player.evaluate(mdl,int(i))
    emit('COMPLETE')
