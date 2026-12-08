"""Cache overlay for the original v3 packer. No model initialization or optimizer steps."""
from pathlib import Path
import numpy as np,sys,json,hashlib
from subset50 import read,sha
def load(run,folder):
    sys.path.insert(0,str(run/'code'))
    import train_v3 as src
    class Selected(src.Dataset):
        def __init__(self):
            super().__init__(run/'cache')
            rec=read(folder/'selection.json'); train=rec['splits']['train']
            assert all(rec['source'][k]==v for k,v in self.signature.items())
            self.starts={s:np.load(folder/(s+'.npy'),allow_pickle=False) for s in ('train','val','test')}
            self.metadata.update(read(folder/'normalization.json'))
            self.first={k:j for k,j in self.first.items() if j in train['rows']}
            self.length={i:self.length[i] for i in self.first}
            assert sorted(self.first)==np.load(folder/'train_first.npy',allow_pickle=False).tolist()
            self.middle=np.load(folder/'train_middle.npy',allow_pickle=False)
            self.sig=hashlib.sha256(self.middle.astype('<i8').tobytes()).hexdigest()
            self.selection=rec
            self.selection_sha=sha(folder/'selection.json')
        def plans(self,epoch,group):
            # Preserve the v3 budget, seed and mix. Rotate over the selected starts.
            rng=np.random.default_rng(13000+src.T.SEED+epoch)
            ids=src.T.epoch_order(self.starts['train'],epoch)
            starts=np.concatenate([rng.permutation(list(self.first)) for _ in range((639//len(self.first))+1)])[:640].reshape(320,2)
            middle=rng.choice(self.middle,size=(320,2),replace=True)
            draws=rng.random((320,4));pos=0
            for b in range(320):
                seeds=np.r_[starts[b],middle[b]]
                blocks=np.full((4,8),-1,dtype=np.int64)
                lens=np.array([self.length.get(i,3) for i in seeds])
                for k in range(3):
                    ok=lens>k
                    blocks[k,:4][ok]=seeds[ok]+8*k
                ordinary=blocks<0
                n=int(ordinary.sum());blocks[ordinary]=ids[pos:pos+n];pos+=n
                yield blocks,ordinary,draws[b]<src.probability(group,epoch)
            assert pos+3<=len(ids)
            yield ids[pos:pos+3].reshape(1,3),np.ones((1,3),bool),np.zeros(4,bool)
    return Selected()
def validate(run,folder):
    selected=load(run,folder)
    import train_v3 as src
    full=src.Dataset(run/'cache')
    r=selected.selection
    own=np.full(len(full.state),-1,dtype=int)
    for j,e in enumerate(full.metadata['episodes']):own[e['start']:e['stop']]=j
    selected_ids=set(r['splits']['train']['rows'])
    frame_ids=np.flatnonzero(np.isin(own,list(selected_ids)))
    assert np.array_equal(frame_ids,np.load(folder/'train_frames.npy'))
    assert np.array_equal(np.intersect1d(frame_ids,full.starts['train']),selected.starts['train'])
    assert np.array_equal(np.intersect1d(frame_ids,full.middle),selected.middle)
    for s in ('val','test'):
        assert np.array_equal(full.starts[s],selected.starts[s])
        assert [e['episode_id'] for e in full.metadata['episodes'] if e['split']==s]==r['splits'][s]['ids']
    hits=np.load(folder/'correction_windows.npy')
    assert set(hits)<=set(selected.starts['train'])
    report={}
    for k,ds in [('before',full),('after',selected)]:
        available=list(range(61)) if k=='before' else sorted(selected_ids)
        allowed=np.isin(own,available)
        n=0;corr=0;used=set()
        for epoch in range(1,51):
            ids=np.concatenate([x.ravel() for x,_,_ in ds.plans(epoch,'C')])
            assert len(ids)==10243 and (ids>=0).all() and allowed[ids].all() and allowed[ids+7].all()
            normal=ids[~np.isin(ids,list(ds.first))]
            assert allowed[normal-7].all() and (own[normal-7]==own[normal+7]).all()
            used.update(own[ids].tolist())
            n+=len(ids);corr+=int(np.isin(ids,hits).sum())
        assert used==set(available)
        report[k]=dict(episodes=len(used),sample_slots=n,matched_slots=corr,percent=round(corr*100/n,4))
    # Load selected real start, ordinary and chained windows, on CPU only.
    ids=np.array([min(selected.first),selected.starts['train'][0],selected.middle[-1],selected.middle[-1]+8,selected.middle[-1]+16])
    images,ix,state,prior,targets,valid=selected.pack(ids,'cpu')
    assert ix.shape==(5,8) and targets.shape==(5,8,7)
    assert np.array_equal(prior[0].numpy(),state[0].numpy())
    for i,t in enumerate(ids):
        assert np.array_equal(valid[i].numpy(),full.valid[t:t+8])
        assert np.array_equal(targets[i].numpy(),full.command[t:t+8])
    report['holdout_identical']=True
    report['cpu_pack']=len(ids)
    return report
if __name__=='__main__':print(json.dumps(validate(Path(sys.argv[1]),Path(__file__).parent)))
