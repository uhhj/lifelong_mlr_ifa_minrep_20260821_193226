from compare import *
"""Cross-check the M7 comparison using the unchanged arm command conversion.
All controllers are pure numerical functions. No CAN or USB endpoints are constructed.
"""
from i1_native_can import bounded_i1_target
from i2_m6_motion import coordinated
from i2_m5_motion import blend_target
def projection(f,j,q):
    prev=f.sent[j-1]['sent']if j else f.start['initial']
    dt=(f.sent[j]['mono_ns']-(f.sent[j-1]['mono_ns']if j else f.t0))/1e9
    b=bounded_i1_target(q,f.sent[j]['measured_at_send'],prev,dt,b3_tracking=True,arm_only=True)
    return coordinated(prev,blend_target(q,prev,b,0.),f.sent[j]['q'],q,0.)
def score(f,j,p,q):
    now=f.xq[j,:2]
    xy=fk(p)[0][:,:2]
    err=np.linalg.norm(now-q,axis=1)-np.linalg.norm(xy-q,axis=1)
    return [int((err>0).sum()),round(err.mean(),4)]
@torch.inference_mode()
def m7check():
    f=Trial(5).inputs()
    a,b,c,k=phases(f);assert [k,c,f.c]==[280,347,360]
    m=SettleHeld(cfg)
    m.reset_history()
    full=[]
    with torch.jit.optimized_execution(False):
        for j in range(f.c+1):
            full.append(m.predict_window(*payload(f,f.rows[j])))
    go=np.asarray(full)
    jj=np.arange(k,c)
    pairs=np.array([projection(f,j,full[j])for j in jj])
    predicted=go[jj,:6]
    shifted=f.xyz[f.c,:2]
    a1,b1,g1=firstgoal(f)
    opts=dict(obs_close=shifted,mean_close=f.xyz[f.c:f.c+12,:2].mean(0),top_map=g1)
    actions=dict(M7_raw=f.p[jj,:6],M7_sent=f.out[jj,:6],settle_raw=predicted,settle_projected=pairs)
    val={n:{key:score(f,jj,u,q)for key,u in actions.items()}for n,q in opts.items()}
    counts=[]
    for i in np.arange(-10,11,2):
        for h in np.arange(-10,11,2):
            if i*i+h*h<=100:
                counts.append([score(f,jj,u,shifted+[i,h])[0]for u in actions.values()])
    counts=np.asarray(counts)
    p=(counts[:,1]>counts[:,3])
    delayed=np.linalg.norm(f.xyz[jj,:2]-shifted,axis=1)-np.linalg.norm(f.xyz[jj+1,:2]-shifted,axis=1)
    tr=go[:,6]
    output(dict(trial=6,span=[int(k),int(c)],n=len(jj),changes=[[j,tr[j]]for j in [0,*flip(tr)]],rows=val,
        projected_n=len(pairs),changes_max_mm=float(np.max(np.linalg.norm(fk(predicted)[0]-fk(pairs)[0],axis=1))),
        physical_further_steps=(delayed<0).sum(),confirmed_focus_n=len(p),m7_higher_sent=int(p.sum()),
        counts_span=np.stack([counts.min(0),counts.max(0)]),order=list(actions)))
if __name__=='__main__':m7check()
