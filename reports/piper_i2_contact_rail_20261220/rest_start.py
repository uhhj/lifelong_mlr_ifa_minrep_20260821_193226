"""Sensitivity from matched static initial states and matching past commands.
Reuses the archived model displacements and sample intervals, not a hardware trial.
"""
from refresh_state import *
def cold(b,ar,w,segment,steps):
    ix=b.windows(steps,segment)
    n=len(ix)
    assert n>0
    origin=b.q[ix].copy()
    q=m=previous=origin
    increments=np.zeros((len(ix),steps,6))
    batch=np.arange(n)
    ends=numpy(ar['p'])[:,:6]-b.q
    ok=np.ones(n,bool)
    for h in range(steps):
        a=ix+h;req=q+ends[a]
        u=[]
        for j,row in enumerate(a):
            actual=b.rows[row]['measured_at_send']
            dt=(b.t[row]-b.t[row-1])/1.e9
            last=previous[j].tolist()+[b.rows[row-1]['sent'][6]]
            target=req[j].tolist()+[float(ar['p'][row,6])]
            obs=m[j].tolist()+[actual[6]]
            camera=q[j].tolist()+[b.rows[row]['q'][6]]
            try:
                arm=bounded_i1_target(target,obs,last,dt,b3_tracking=True,arm_only=True)
            except (TargetGuardFault,ValueError):
                ok[j]=False;u.append(previous[j]);continue
            u.append(coordinated(last,blend_target(target,last,arm,0.),camera,target,0.))
        previous=np.array(u)[:,:6]
        increments[:,h]=previous-origin
        values=[]
        for t in range(2):
            look=b.look[t][a+1]-ix[:,None]
            assert look.max()<=h
            effect=np.where((look>=0)[:,:,None],increments[batch[:,None],np.maximum(look,0)],0.)
            values.append(origin+(effect*w[t]).sum(1))
        q,m=values
    return dict(measured=displacement(origin,m),command=displacement(origin,previous),ok=ok)
def compare(names):
    prep(False)
    weights,_=kernel(samples('train'))
    profiles=priv('centered_comparison_private')['profiles']
    b=[Trace(Recorded(i).sent,r['windows']['gripped'])for i,r in enumerate(profiles)]
    for name in names:
        ars=[previous_cache('centered',i)if name in ['rail','zero']else cached(name,i)for i in range(6)]
        if name=='zero':
            for t,r in zip(b,ars):r['p'][:,:6]=torch.tensor(t.q)
        results={}
        parts={}
        for tag in ('hold','empty','reference'):
            entries=[cold(b[i],ars[i],weights,profiles[i]['windows'][seg],6)for i,seg in BOOK[tag]]
            assert all(g['ok'].all()for g in entries)
            results[tag]=[describe(np.vstack([g[field]for g in entries]))for field in ('measured','command')]
            parts[tag]=[describe(g['measured'])for g in entries]
            if name=='zero':assert max(float(np.max(abs(g['measured'])))for g in entries)<1.e-7
        save(name+'_cold',dict(total=results,parts=parts,station_ok=clean(),code=sha(Path(__file__))))
        print(name,results['hold'][0],results['empty'][0],flush=True)
    assert clean()
    print('PASS',flush=True)
if __name__=='__main__':compare(sys.argv[1:])
