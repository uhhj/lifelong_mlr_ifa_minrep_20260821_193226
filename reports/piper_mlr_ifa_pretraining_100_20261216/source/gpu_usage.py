"""Log this job's GPU use to its local run directory while the child is alive."""
import json,sys,subprocess,threading,time,os,datetime
from pathlib import Path
root=Path(__file__).resolve().parent
pid=sys.argv[1]
def running():
    try:return Path('/proc',pid,'cwd').resolve(strict=True)==root
    except OSError:return False
p=subprocess.Popen(['nvidia-smi','pmon','-s','um','-d','1'],stdout=subprocess.PIPE,text=True)
q=subprocess.Popen(['nvidia-smi','--query-gpu=utilization.gpu,temperature.gpu,memory.used,power.draw','--format=csv,noheader,nounits','-l','1'],stdout=subprocess.PIPE,text=True)
last=['0']*4
def pollgpu():
    global last
    for raw in q.stdout:last=raw.split(', ')
threading.Thread(target=pollgpu,daemon=True).start()
try:
    with (root/('gpu_'+pid+'.jsonl')).open('x') as f:
        for raw in p.stdout:
            if not running():break
            v=raw.split()
            if len(v)<10 or v[1]!=pid:continue
            g=last
            if not (root/'progress.json').exists():continue
            phase=json.loads((root/'progress.json').read_text())
            r=dict(time=datetime.datetime.now().astimezone().isoformat(),pid=int(pid),
                epoch=phase.get('epoch'),phase=phase.get('phase'),step=phase.get('step'),
                sm=int(v[3]) if v[3].isdigit() else 0,used_mib=int(v[9]),gpu=int(g[0]),temp=int(g[1]),watts=float(g[3]))
            f.write(json.dumps(r)+'\n')
            f.flush()
finally:
    for proc in (p,q):proc.terminate()
