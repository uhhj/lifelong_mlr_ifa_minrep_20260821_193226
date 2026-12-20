"""Use training sources alone for the input coordinate system."""
from origin import *
from transition_bank import post_bank,post_z,POST
from observation import *
def fit():
    begin(False)
    sp='train'
    b=post_bank(sp)
    h=numpy(b['h'])
    q=h[:,-1,:6].astype(float)
    w=h[:,-1,6]
    t=numpy(b['stage']);typ=numpy(b['typ'])
    hold=(typ<=1)&(t==PULL)
    pos=fk(q[hold])[0]
    dep=np.percentile(pos[:,1],[5,20,40,60,75,86,96])
    constants=dict(position=np.median(pos,0).tolist(),joints=np.median(q[hold],0).tolist(),
            low=float(np.median(w[typ==3])),finger=float(np.median(w[hold])),
            depth=dep.tolist(),width=float(np.median(np.diff(dep))*.94))
    inp=h[:128].copy();inp[:,:,6]*=.001
    count=sum(v.shape[1]for v in descriptors(inp,constants))
    z=numpy(post_z('train','recent')).astype(float)
    head=source_model('cpu').policy_head
    W=head.share[0].weight.detach().cpu().numpy().astype(float)
    # Choose input directions with low pre-existing content and low influence at initialization.
    cost=z.T@z/len(z)+.057*W.T@W
    e,r=np.linalg.eigh(cost)
    rng=np.random.default_rng(17031)
    a,b=np.linalg.qr(rng.standard_normal((count,count)))
    M=a@r[:,:count].T
    assert np.max(abs(M@M.T-np.eye(count)))<1e-7
    p=DEST/'statistics_private.pt'
    if not p.exists():store_pt('statistics_private',dict(matrix=torch.tensor(M),constants=constants))
    ref=load_reference()
    assert np.allclose(ref['matrix'],M) and ref['constants']==constants
    write('statistics',dict(source='train',n=len(z),dims=count,position_count=len(dep),low=constants['low'],
        std=rnd(np.percentile(np.std(z[:5000]@M.T,0),[10,50,90])),source_hash=sha(FROZEN_DIR/'train_z_recent.pt'),
        file=sha(p),intact=verify()))
    print('PASS FEATURE',constants,count,flush=True)
if __name__=='__main__':fit()
