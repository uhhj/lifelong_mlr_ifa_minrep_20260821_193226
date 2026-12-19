"""Independent recomputation of the original fixed six-axis push diagnostic."""
from optimize import *
from archived import get_logs
def run(s,paths):
    src.ch.setup();audit(s);ctx=init_stage(s)
    original=src.DIAG
    ref=read(original/'push_review.json')['field']
    prior=read(original/'interventions.json')
    name=read(ROOT/'push_selection.json')['name']
    intents=np.load(ROOT/('private_'+name+'.npz'))
    firmware=read(ROOT/('endtoend_'+name+'.json'))
    assert sha(ROOT/('private_'+name+'.npz'))==read(ROOT/('regression_'+name+'.json'))['paths']
    out=[]
    def fk(q):return ctx[0].fk(q[:,:6].astype(float))[0]
    for i,a,h in get_logs(paths):
        if i<3:continue
        cmd=intents['causal'+str(i)]
        b=database(i,False,device='cpu')
        arm=array(b['arm'])
        assert digest(arm)==firmware['measurements'][i]['arm_hash']
        obs=fk(np.array([r['q']for r in a]))
        sent=fk(np.array([r['sent']for r in a]))
        predicted=fk(arm)
        span=prior[i]['motion']
        start,end=span['push_start'],span['push_end']
        t=np.arange(start,min(end,len(a)-6))
        keep=t[(obs[t+6,1]-obs[t,1])>4.]
        good=predicted[keep,1]>obs[keep,1]
        frame=ref[i-3]['motion']['stroke']
        assert int(good.sum())==frame['modal'] and len(keep)==frame['n']
        closed=cmd[keep]==5
        out.append(dict(i=i,n=len(keep),correct=int(good.sum()),jaw5=int(closed.sum()),
                 joint_match=int((closed&good).sum()),archived=int((sent[keep,1]>obs[keep,1]).sum())))
    save('arm_diagnostic',dict(items=out,frames=sum(x['n']for x in out),aligned=sum(x['correct']for x in out),
            previous=sha(original/'push_review.json'),source=sha(Path(__file__)),inputs=sha(ROOT/('endtoend_'+name+'.json'))))
    print(out,flush=True)
if __name__=='__main__':run(Path(sys.argv[1]),list(map(Path,sys.argv[2:])))
