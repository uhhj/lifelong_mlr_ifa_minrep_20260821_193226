"""Launch exactly one I2 J run with preflight and isolated smoke."""
import time,os,sys,subprocess,json
from pathlib import Path
D=Path(__file__).resolve().parent.parent
while not (D/'data_summary.json').exists():
    if not Path('/proc/'+(D/'cache1.pid').read_text()).exists():raise RuntimeError('cache build incomplete')
    time.sleep(5)
for stage in ('preflight','smoke','train'):
    print(stage,time.ctime(),flush=True)
    with open(D/(stage+'.log'),'a') as f:
        subprocess.run([sys.executable,'-u','-B','code/train5.py','J',stage],cwd=D,check=True,stdout=f,stderr=subprocess.STDOUT)
    print('passed',stage,time.ctime(),flush=True)
print('finished',time.ctime())
