"""Recompute the auxiliary contact and phase diagnostics without GPU inference."""
from aligned import *
import hashlib

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify():
    mem=Memory()
    meta=rd(s/'profiles.json')[profile]
    assert meta['gripper_transport']=='pika_usb17'
    assert [meta['gripper_close_mm'],meta['gripper_open_mm']]==[5,55]
    hashes={}
    for k,item in (('J35',meta['staged']['front']),('JP0',meta['staged']['post']),('E03',meta)):
        hashes[k]=digest(s.parent/item['checkpoint'])
        assert hashes[k]==item['sha256']
    chosen=rd(root/'aligned_selection.json')
    params=chosen['params']
    train_ix=np.concatenate([windows(m)for m in marks if m['split']=='train'])
    assert (train_ix==mem.ix).all()
    evidence=[]
    for i,m in enumerate(marks):
        if m['split']!='test':continue
        idx,q,v=inputs(str(i))
        st=phase(m,idx)
        held=st==2
        pre=st==0
        data=np.load(root/f'aligned_{i}.npz')
        a=data['contact']
        base=np.load(root/f'old_{i}.npz')
        assert np.array_equal(idx,data['ix']) and np.array_equal(idx,base['ix'])
        assert not np.intersect1d(idx,train_ix).size
        fake=q.copy()
        fake[held,6]=5.
        swaps=mem.infer(fake,v,params)
        after=np.array([u['post']for u in swaps])
        gt=np.isin(st,[3,4,5,6,7])
        early=idx<m['second'][0]
        evidence.append([round(float(x),4) for x in [
            a[pre].mean(),a[held].mean(),data['post'][held].mean(),
            np.mean([u['contact']for j,u in enumerate(swaps)if held[j]]),
            after[held].mean(),data['post'][gt].mean(),
            np.mean(np.argmax(data['stage'],1)==st),np.mean(base['back'][held]),
            np.mean(after[early]),np.mean(data['post'][early])]])
    save('audit.json',dict(params=params,sha256=hashes,train_windows=len(train_ix),
        stage_counts=np.bincount(mem.stage).tolist(),split=dict(collections.Counter(m['split'] for m in marks)),
        diagnostics=evidence,mean=np.mean(evidence,0).round(4).tolist()))
if __name__=='__main__':
    verify()
