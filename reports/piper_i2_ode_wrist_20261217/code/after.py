"""Offline dependencies for the fixed I2 experiment. No connection to live control."""
from pathlib import Path
import subprocess,json,time,sys,os
D=Path(__file__).resolve().parents[1]
def completed(p):
    return p.exists() and p.stat().st_size>0
def wait(p):
    while not completed(p):
        time.sleep(20)
def execute(program,log,output,args=()):
    if completed(output):return
    print(time.ctime(),log,'begin',flush=True)
    with (D/(log+'.log')).open('a') as f:
        subprocess.run([sys.executable,'-B','-u','code/'+program]+list(args),
            cwd=D,check=True,stdout=f,stderr=subprocess.STDOUT)
    assert completed(output)
    print(time.ctime(),log,'done',flush=True)
if __name__=='__main__':
    wait(D/'JP0/weights/ema_010.pt')
    execute('fit_post.py','obs35',D/'post/OBS/ema_035.pt',['OBS'])
    execute('fit_post.py','e03',D/'post/delay/fitted.json',['E03'])
    wait(D/'variants/J/weights/ema_035.pt')
    execute('fit_wrist.py','wrist',D/'wrist/metrics.json')
    execute('evaluate_i2.py','validate_i2',D/'evaluation.json')
    print('staged policy complete',time.ctime(),flush=True)
