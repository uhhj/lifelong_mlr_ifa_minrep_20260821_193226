"""Final paired verification. All outputs stay under the independent experiment directory."""
from p4 import *
import subprocess
if __name__=='__main__':
    old=audit()
    for nm in sys.argv[1:]:
        assert nm in ['multi4','field4','step4','diagnostic4','stream4','session4','robust4','feedback4']
        log('START',nm)
        subprocess.run([sys.executable,'-B','-u',str(D/(nm+'.py'))],check=True)
        log('DONE',nm)
    assert audit()==old
    log('PASS recheck')
