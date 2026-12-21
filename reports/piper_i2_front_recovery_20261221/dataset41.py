"""Read the same 50/8/8 successful episodes and the frozen E15 observations. No field data in fitting."""
from common41 import *
sys.path.insert(0,str(P4))
import torch,cv2
import p4
from p4 import array,items,phase_episodes,fk
torch.set_num_threads(3);cv2.setNumThreads(1)
def table(sp,verify=True):
    if sp=='test':assert (D/'selection.json').is_file()
    d=P4/('demo_'+sp+'.pt')
    if verify:assert sha(d)==read(d.with_suffix('.json'))['hash']
    b=p4.load(d);a=p4.banks()
    u=p4.frozen(sp,verify)
    for k,k2 in [('idx','j'),('ep','ep'),('stamp','stamp'),('valid','valid'),('x','x'),('edges','edges'),('code','code')]:
        assert torch.equal(b[k],u[k2])
    if verify:
        g=p4.validate_split(sp,u);ref=read(BASE/'audit.json')['groups'][sp]
        for k in ('index_hash','valid','episodes','windows','gaps'):assert ref[k]==g[k]
        win=np.load(I/'windows.npz')['I2_'+sp]
        ii,jj=win[:,:-1],win[:,1:]
        take=(ii<len(a['state']))&(jj<len(a['state']))
        assert np.all(jj[take]-ii[take]==1) and not np.any(a['gap_after'][ii[take]])
        save('verified_'+sp,g)
    return a,{**{k:array(t) for k,t in b.items()},'steady':array(u['steady']),'sustain':array(u['sustain'])}
def dataset(sp):
    a,b=table(sp)
    j=b['idx'];e=b['ep'];mask=b['valid']&a['gripper_valid'][j]
    q=b['x'][:,-56:].reshape(-1,8,7).astype(float)
    assert np.isfinite(q).all()
    pos=fk(q[:,-1,:6])[0]
    m=read(p4.B/('anchors_'+sp+'_private.json'))
    edges=b['edges']
    at=edges[e,0]
    first=j-at
    r=j-edges[e,1]
    t=a['stamps_ns']
    ids=np.arange(len(e))
    seat=np.array([v['seat']if v else int(p[0]+8)for v,p in zip(m,edges)])
    turn=np.array([v['turn']if v else int(p[0]+10)for v,p in zip(m,edges)])
    ok=np.array([bool(v)for v in m])
    j0=np.array([np.where(e==v)[0][0] for v in range(len(edges))])
    arms=np.c_[pos, q[:,-1,6]*1000]
    aux=dict(j=j,e=e,t=b['t'],mask=mask,h=q,c=first,r=r,seat=j-seat[e],turn=j-turn[e],ok=ok[e],
         code=b['code'],base=b['axes'],jaw=b['raw'],stage=b['route'],steady=b['steady'],sustain=b['sustain'],
         j0=j0,edges=edges,p=pos,start=pos[j0],stop=np.array([el['stop']for el in items(sp)])[e])
    put('demo_'+sp,**aux)
    def stat(matrix):return np.percentile(matrix,[10,50,90],0).round(2).tolist()
    summary=dict(windows=len(j),valid=int(mask.sum()),episodes=len(seat),contacts=int(ok.sum()),
       when=stat((t[edges[:,0]]-t[j[j0]])/1e9),close=stat(arms[first==0]),seat=stat(arms[(j==seat[e])&ok[e]]),
       end=stat(arms[r==0]),offset=stat(seat-edges[:,0]),travel=stat((t[edges[:,1]]-t[edges[:,0]])/1e9))
    save('stats_'+sp,summary)
    emit(sp,summary)
if __name__=='__main__':
    groups=read(C/'metadata.json')['episodes']
    assert len(set(v['episode_id']for v in groups))==len(groups)==66
    assert collections.Counter(v['split']for v in groups)==dict(train=50,val=8,test=8)
    sets=[set(np.load(I/'windows.npz')['I2_'+s][:,-1])for s in ('train','val','test')]
    assert len(set.union(*sets))==sum(len(x)for x in sets)
    for sp in sys.argv[1:]:dataset(sp)
    emit('COMPLETE')
