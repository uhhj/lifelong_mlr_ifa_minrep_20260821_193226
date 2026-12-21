"""Run the final comparisons and independent checks on the already stored predictions."""
from common41 import *
import subprocess
if __name__=='__main__':
    assert (D/'sync.log').read_text().endswith('COMPLETE\n')
    for a in [['analysis41.py','sync'],['timing41.py','sync','1','3','4','10'],['verify41.py','check'],['confirm41.py']]:
        subprocess.run([sys.executable,'-B','-u']+a,cwd=D,check=True)
    emit('REVIEW COMPLETE')
