"""Run once after sealing, with no optimization or model selection calls."""
from common41 import *
import subprocess
if __name__=='__main__':
    assert (D/'selection.json').is_file()
    for cmd in [['dataset41.py','test'],['eyes41.py','test'],['score41.py','test']]:
        subprocess.run([sys.executable,'-B','-u']+cmd,cwd=D,check=True)
    emit('HOLDOUT COMPLETE')
