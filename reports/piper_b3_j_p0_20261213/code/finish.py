"""Run validation, test, the locked replay, and final audit after training exits."""
from pathlib import Path
import json,time,os,sys,subprocess,fcntl

D=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
with (D/'final.lock').open('a') as fp:
    fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        status=D/'weights/status.json'
        if status.exists() and read(status)['stage']=='complete':break
        pid=(D/'train.pid').read_text().strip()
        if not Path('/proc',pid).exists():
            if status.exists() and read(status)['stage']=='complete':break
            raise RuntimeError("training stopped early")
        time.sleep(15)
    for name,script,args in [('eval','evaluate_p0.py',[]),('replay','field_p0.py',['final']),('audit','audit_p0.py',[])]:
        print(name,time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
        with (D/(name+'.log')).open('a') as l:
            subprocess.run([sys.executable,'-B','-u',str(D/script)]+args,cwd=D,stdout=l,stderr=subprocess.STDOUT,check=True)
    assert read(D/'done.json')['verified']
    print('accepted',time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
