"""Verify the frozen policy, causal 8-view windows and the existing train/validation/test membership."""
from provenance import *
import torch
sys.path.insert(0,str(J))
import p4
from p4 import load,array,banks,items,changes,pct,fk,phase_episodes
sys.path.insert(0,str(S))
from jointview_predictor import pose,decode
import cv2
def init(seed=391):
    torch.manual_seed(seed);cv2.setNumThreads(1);np.random.seed(seed);torch.set_num_threads(3)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(.40)
        torch.backends.cuda.matmul.allow_tf32=False
def demo(sp):
    if sp=='test':assert (D/'lock.json').exists()
    p=J/('demo_'+sp+'.pt')
    assert sha(p)==read(p.with_suffix('.json'))['hash']
    return load(p)
def check(sp):
    b=demo(sp);f=p4.frozen(sp,True)
    for a,k in [('idx','j'),('ep','ep'),('stamp','stamp'),('x','x'),('edges','edges'),('valid','valid'),('code','code')]:
        assert torch.equal(b[a],f[k]),k
    d=p4.validate_split(sp,f)
    a=banks();j=array(b['idx']);ep=array(b['ep']);w=np.load(I/'windows.npz')['I2_'+sp]
    intra=(w[:,:-1]<len(a['state']))&(w[:,1:]<len(a['state']))
    u,v=w[:,:-1][intra],w[:,1:][intra]
    assert not np.any(a['gap_after'][u]) and np.all(v==u+1)
    invalid=np.count_nonzero(~array(b['valid']))
    present=valid_early=0
    for i,z in enumerate(phase_episodes(ep)):
        c,r,k,bk,final=map(int,array(b['edges'][i]))
        assert c<r<k<bk<final
        assert items(sp)[i]['start']<=c<r<items(sp)[i]['stop']
        assert j[z[0]]<=c and j[z[-1]]>=bk
        present+=int(r in j[z])
        valid_early+=bool(np.any((j[z]>=r-4)&(j[z]<=r+4)&array(b['valid'])[z]&a['gripper_valid'][j[z]]))
    return dict(**d,release_index_exact=present,nearby_valid=valid_early,cached_demo=read(J/('demo_'+sp+'.json'))['hash'])
def main():
    init()
    u=audit()
    assert read(D/'incident.json')['station']==u['station']
    rows=read(C/'metadata.json')['episodes']
    assert len({x['episode_id']for x in rows})==len(rows)==66
    assert Counter(x['split'] for x in rows)==dict(train=50,val=8,test=8)
    assert not any(x['episode_id'].startswith(tuple(KEYS))for x in rows)
    z=np.load(I/'windows.npz')
    ends=[set(z['I2_'+s][:,-1])for s in ('train','val','test')]
    assert sum(map(len,ends))==len(set.union(*ends))
    for sp in ('train','val'):
        print('check',sp,flush=True);u[sp]=check(sp)
        print(u[sp],flush=True)
    u.update(utc=stamp(),heldout_episodes=8,field_used_in_fit=False)
    save('index',u)
    print('OK')
if __name__=='__main__':main()