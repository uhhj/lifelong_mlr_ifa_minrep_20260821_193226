"""Compare independent batched training decisions with the installed single-window predictor."""
from pathlib import Path
import sys, json, hashlib
job=Path(__file__).resolve().parent
trained=job.parent/'i2_steady_sustain_20261220'
sys.path.insert(0,str(trained))
from candidate import final, Evaluate, seed, torch, np, WIDTH

@torch.no_grad()
def extract():
    seed()
    model=final()
    ev=Evaluate('val')
    dx=torch.cat([model(a)[0]for a in ev.x.flatten(0,1).split(512)]).view(*ev.x.shape[:2],5)
    counts,g,_,_,_=ev.d.run(ev.r,dx,True)
    assert counts==json.loads((trained/'final_demo.json').read_bytes())['data']['val']['val']
    widths=WIDTH[g].astype('<i8')
    values=dict(n=len(g),width_hash=hashlib.sha256(widths.tobytes()).hexdigest(),
        episode_counts=[[int(np.sum(widths[ep['ix']]==w))for w in WIDTH]for ep in ev.d.b['episodes']],
        valid=int(counts['valid']),early=int(counts['early_all']),event_hits=int(counts['event_hits']),
        total_events=int(counts['reference_events']),physical_commands=0)
    target=job/'oracle.json'
    if not target.exists():
        with target.open('x')as f:json.dump(values,f)
    assert values==json.loads(target.read_bytes())
    print('training validation',values,flush=True)
    installed=job/'installed_preview.json'
    if installed.exists():
        got=json.loads(installed.read_bytes())
        assert got['n']==values['n'] and got['targets']==values['width_hash']
        assert [x['counts']for x in got['windows']]==values['episode_counts']
        print('PASS same validation intentions',flush=True)
if __name__=='__main__':extract()
