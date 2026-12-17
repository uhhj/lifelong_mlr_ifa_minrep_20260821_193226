"""I2 offline counterfactual inputs. No station or driver calls."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'i2_e15_ternary_20261218'
sys.path.insert(0,str(OLD))
import ternary as prev
from ternary import *
ROOT=Path(__file__).resolve().parent
def save(name,value):
    (ROOT/name).write_text(json.dumps(value,allow_nan=False,indent=1)+'\n')
def verify():
    check()
    assert sha(OLD/'ternary.py')=='a5e0360ae2fcf5087cac0ae0c843defb42561eec4e4048aa6fca7dc6b60c54c1'
    assert sha(INC/'windows.npz')=='cc3e7274bfa5163c3eb6d26f7b5f73c4237d5345dd47692a7aa972d8f3299437'
    assert sha(JAW/'train_private.pt')=='3f22d2e27a70584acfa6c340c5eb85b08f645030cf8bf1b5a6319ac5a7f5f4ac'
    assert sha(JAW/'val_private.pt')=='d40617a6832d19257b222e303f2cb97b0ee9f9bfee84ea5a260e9a1dcf91abfd'
    eps=read(CACHE/'metadata.json')['episodes']
    assert len({e['episode_id'] for e in eps})==len(eps)==66
    assert [sum(e['split']==sp for e in eps)for sp in ('train','val','test')]==[50,8,8]

# Target indices are 0 for 5, 1 for 30, 2 for 55 mm.
def details(sp):
    idx,q,op,near,ok,es=targets(sp)
    j=idx[:,-1]
    goal=np.full(len(j),-1);prior=goal.copy();last=goal.copy()
    dt=goal.copy();ref=goal.copy();next_d=goal.copy()
    for k,e,o in es:
        assert len(e)>=5
        seq=np.array([2]+[2 if h%2 else (1 if h==2 else 0) for h in range(len(e))])
        step=np.searchsorted(e,j[k],side='right')
        goal[k]=seq[step];prior[k]=seq[np.maximum(step-1,0)]
        last[k]=np.r_[2,goal[k[:-1]]]
        ref[k]=np.r_[-10000,e][step]
        dt[k]=j[k]-ref[k]
        next_d[k]=np.r_[e,10**8][step]-j[k]
    assert np.all(goal>=0) and np.array_equal(goal==2,op.astype(bool))
    return dict(idx=idx,q=q,j=j,goal=goal,prior=prior,last=last,ok=ok,es=es,
                dt=dt,ref=ref,next_d=next_d)
@torch.inference_mode()
def stale(net,d,base,index):
    # Freeze only post-switch jaw feedback. Retain real vision and six axes.
    idx=d['idx'];q=d['q']
    chosen=np.flatnonzero(d['dt']<18)
    buf=[]
    for start in range(0,len(chosen),128):
        r=chosen[start:start+128]
        ii=idx[r];t=d['ref'][r]
        state=q[ii].copy()
        mask=(ii>=t[:,None]) & (ii<=d['j'][r,None])
        state[:,:,6]=np.where(mask,q[t-1,6,None],state[:,:,6])
        assert np.array_equal(state[:,:,:6],q[ii,:6])
        buf.append(features(net,base[index[r]],torch.tensor(state,device='cuda'),False).cpu())
    return chosen,torch.cat(buf)
def prepare():
    setup();verify()
    net=original()
    out={}
    for sp in ['train','val']:
        d=details(sp)
        path=INC/f'I2_{sp}.pt'
        assert sha(path)==read(INC/'export.json')['I2_'+sp]['sha256']
        blob=load(path);ix=blob['index'].numpy()
        assert np.array_equal(ix,np.unique(d['idx'],return_inverse=True)[1].reshape(ix.shape))
        full,y,_,valid=load(JAW/f'{sp}_private.pt')
        assert np.array_equal(y.numpy(),d['goal']==2) and np.array_equal(valid.numpy(),d['ok'])
        base=blob['feature'].cuda()
        ids,x=stale(net,d,base,ix)
        assert torch.isfinite(x).all() and torch.equal(x[:,512:-56],full['full'][ids,512:-56])
        assert not x.requires_grad
        torch.save((torch.tensor(ids),x),ROOT/(sp+'_stale.pt'))
        out[sp]=dict(episodes=len(d['es']),windows=len(y),valid=int(valid.sum()),stale=len(ids),
            usable_stale=int(d['ok'][ids].sum()),events=sum(len(e) for _,e,_ in d['es']))
        print(sp,out[sp])
    save('prepared.json',out)
if __name__=='__main__':prepare()
