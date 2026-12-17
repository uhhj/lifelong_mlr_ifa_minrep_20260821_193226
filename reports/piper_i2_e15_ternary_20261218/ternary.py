"""Standalone three-class readout for a frozen E15. Uses the previous jaw experiment."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
JAW=ROOT.parent/'i2_e15_jaw_20261217'
sys.path.insert(0,str(JAW))
from jaw import *
def save(name,value):
    (ROOT/name).write_text(json.dumps(value,allow_nan=False,indent=1)+'\n')
def check():
    info=read(JAW/'verification.json')
    assert sha(CP)==PIN==info['parent']
    assert sha(JAW/'jaw.py')==info['sources']['jaw.py']
    assert sha(INC/'windows.npz')==info['checked']['windows']
    assert sha(JAW/'field_private.npz')==info['files']['field_private.npz']

class Ternary(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.readout=nn.Sequential(nn.Dropout(.15),nn.Linear(d,192),nn.LayerNorm(192),nn.GELU(),
            nn.Dropout(.25),nn.Linear(192,64),nn.GELU(),nn.Linear(64,3))
    def forward(self,x):return self.readout(x)

def labels(sp):
    idx,q,goal,near,valid,episodes=targets(sp)
    j=idx[:,-1]
    y=np.ones(len(j),dtype='int64')
    available=0
    for k,edges,old in episodes:
        for e,t in enumerate(edges):
            window=k[(j[k]>=t)&(j[k]<t+4)]
            assert (y[window]==1).all()
            y[window]=0 if e%2==0 else 2
            available+=int(valid[window].any())
    assert (goal[y==0]==0).all() and (goal[y==2]==1).all()
    report=dict(episodes=len(episodes),n=len(idx),valid=int(valid.sum()),counts=np.bincount(y[valid],minlength=3).tolist(),
         events=sum(len(e)for k,e,o in episodes),events_with_labels=available)
    return y,valid,goal,j,episodes,report

def evaluate(pred,details):
    y,ok,goal,j,episodes,report=details
    mat=np.bincount(3*y[ok]+pred[ok],minlength=9).reshape(3,3)
    f1=2*mat.diagonal()/np.maximum(1,mat.sum(0)+mat.sum(1))
    hits=actual=expected=0
    kept=np.zeros(len(pred),bool)
    for k,edges,old in episodes:
        # Causal state, with no reset on a missed event. Only score event
        # matches on valid rows. Keep the original noncontiguous indices.
        a=pred[k]
        prev=np.maximum.accumulate(np.where(a!=1,np.arange(len(k))+1,0))
        op=np.r_[True,a==2][prev]
        kept[k]=op
        change=np.flatnonzero((op!=np.r_[True,op[:-1]])&ok[k])
        actual+=len(change)
        expected+=len(edges)
        used=set()
        for e,t in enumerate(edges):
            opts=[n for n in change if n not in used and op[n]==bool(e%2) and abs(int(j[k[n]])-int(t))<=6]
            if opts:
                used.add(min(opts,key=lambda n:abs(int(j[k[n]])-int(t))))
                hits+=1
    event_f1=2*hits/(expected+actual)
    acc=float(np.mean(kept[ok]==goal[ok]))
    score=.5*event_f1+.3*acc+.2*float(f1.mean())
    return dict(score=score,event_f1=event_f1,matched=hits,expected=expected,predicted=actual,
        open_close_acc=acc,macro_f1=float(f1.mean()),class_f1=f1.tolist(),confusion=mat.tolist())

def locked():
    path=ROOT/'ternary.pt'
    assert sha(path)==read(ROOT/'selection.json')['sha256']
    ck=load(path)
    assert ck['base']==PIN
    m=Ternary(len(ck['mu']))
    m.load_state_dict(ck['weights'],strict=True)
    return m.requires_grad_(False).cuda().eval(),ck['mu'].cuda(),ck['sd'].cuda()
def infer(head,x):
    net,mu,sd=head
    return net((x-mu)/sd).softmax(1)
