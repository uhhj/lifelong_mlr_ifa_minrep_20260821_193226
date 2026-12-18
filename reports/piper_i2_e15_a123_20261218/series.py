"""Run exactly the paired A1, A2, A3 experiment. Lock selections before holdout."""
import subprocess
from fit_heads import *

def run(s):
    check();station_audit(s)
    smoke=read(ROOT/'smoke.json')
    assert all(x['causal']and x['applied'] for x in smoke['smoke'].values())
    files=['prepare.py','memory.py','rollout.py','fit_heads.py','series.py','smoke.json','prepared.json']
    hashes={k:sha(ROOT/k) for k in files}
    assert not (ROOT/'lock.json').exists()
    progress={}
    for name in ORDER:
        assert all(sha(ROOT/k)==h for k,h in hashes.items())
        if not (ROOT/(name+'.json')).exists():
            print('start',name,flush=True)
            subprocess.run([sys.executable,'-B','-u','fit_heads.py',str(s),name],check=True)
        receipt=read(ROOT/(name+'.json'))
        assert receipt['sampler_digest']==smoke['sampler']['index_sha']
        assert receipt['smoke']==hashes['smoke.json']
        assert len(receipt['epochs'])==30 and receipt['updates']==2430
        best=max(receipt['epochs'],key=rank)
        assert best==receipt['best'] and receipt['weight_hash']==sha(ROOT/(name+'.pt'))
        progress[name]=dict(hash=receipt['weight_hash'],epoch=best['epoch'],score=best['score'],history=sha(ROOT/(name+'.json')))
        print('verified',name,best['epoch'],best['score'],flush=True)
    check();station_audit(s)
    assert all(sha(ROOT/k)==h for k,h in hashes.items())
    dump('lock',dict(models=progress,sources=hashes,base=PIN,A0=A0,parent=PARENT))
    print('locked',flush=True)
    subprocess.run([sys.executable,'-B','-u','prepare.py',str(s),'--held-out'],check=True)
    print('done',flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
