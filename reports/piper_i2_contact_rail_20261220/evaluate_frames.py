"""Load the offline coordinate registry before the paired comparisons."""
import replay_current  # Resolve this round's contact_bank before the prior scripts.
from intermediate import extend
extend()
def execute(task,names):
    if task=='pairs':
        from replay_local import r
        r.evaluate(names)
    elif task=='refresh':
        from refresh_state import run
        run(names,False)
    elif task=='test':
        from held_demo import run
        run(*names)
    elif task=='verify':
        from pack_arm import verify
        verify(names[0],False)
    else:
        assert task=='smoke'
        from pack_arm import verify
        verify(names[0],True)
if __name__=='__main__':
    import sys
    execute(sys.argv[1],sys.argv[2:])
