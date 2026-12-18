"""Rebuild the A4 wrist tiles from the 8 recorded observation windows, never from future frames."""
from refine import *
import cv2
from functools import lru_cache
HASHES={
  "field_index.json": "ce07794ada6d46e5212dcb93abd14a21b218c447d99c83ad83e135cdc4987b74",
  "replay.json": "f645d042a2906f0b0bc064e61fea6339d97bfecdfa4eaf9ffc5d029634076b9a",
  "durations_A2.json": "cf87e9a1676166bf11b25d393e95479bb0ccbffd9cb86050b9a566641bc9a24e",
  "field_A2_causal.json": "5c7f5505b4bbd4094f7332bedee9964480dd0cc9e3112777e1f08df742e27d15",
  "field_A2_matched.json": "68ba4b926d2ca0e04e91d74a9b394126019704f6cfefdf32d10deae2cca7fee2"
}
def valid_refs():
    assert all(sha(BASE/k)==v for k,v in HASHES.items())
    obj=read(BASE/'field_index.json')
    assert obj['lock']==sha(BASE/'lock.json')
    assert len(obj['logs'])==8 and sum(z['length']for z in obj['logs'])==3913
    return obj
def database(i,enhanced,device='cuda'):
    ref=read(D/'field_index.json')
    row=ref['logs'][i]
    path=BASE/f'field_{i}.pt'
    assert sha(path)==row['private_hash']
    item={k:v.to(device) for k,v in load(path).items()}
    assert digest(array(item['arm']))==row['arm_sha']
    if enhanced:
        p=D/f'wrist_{i}.pt'
        assert sha(p)==row['side_hash']
        box=load(p)['pixels'].to(device)
        assert digest(array(box))==row['wrist_sha']
        item=pack(item,box)
    assert torch.allclose(item['x'][0,:,-1]*1000,item['width'].float(),atol=1.e-4)
    return item
def build(s,paths):
    src.ch.setup();verify(s)
    lock=check_lock();prior=valid_refs()
    ctx=init_stage(s);cube,_,m,_=ctx
    records=[]
    for i,window,h in archived.get_logs(paths):
        row=prior['logs'][i]
        folder=paths[i].with_suffix('')
        assert sha(paths[i])==row['log'] and sha(folder/'inputs.jsonl')==row['inputs']
        db=load(BASE/f'field_{i}.pt')
        assert sha(BASE/f'field_{i}.pt')==row['private_hash']
        assert len(window)==len(h)==len(db['arm'])==row['length']
        assert digest(array(db['arm']))==row['arm_sha']
        @lru_cache(maxsize=64)
        def load_wrist(name):
            rgb=cv2.cvtColor(cv2.imread(str(folder/name)),cv2.COLOR_BGR2RGB)
            wrist=rgb[:,192:].transpose(2,0,1)
            return tile(wrist[None])[0],cube.wrist(wrist)
        pictures=[];evidence=[]
        for j,obs in enumerate(h):
            assert len(obs['window'])==8 and len(obs['history'])==8
            selected=[load_wrist(obs['window'][a]['images']['model'])for a in [7,0,1,2]]
            pictures.append([a[0]for a in selected])
            evidence.append(selected[0][1])
        expected=(np.stack(evidence)-m.norm['center'][26:])/m.norm['scale'][26:]
        discrepancy=float(np.abs(expected.astype('float32')-array(db['stage'][0,:,26:])).max())
        assert discrepancy<1e-5
        features=np.stack(pictures)
        cue=side(features[:,0],features[:,1:])
        assert cue.shape==(len(h),CUES) and np.isfinite(cue).all()
        assert torch.equal(db['stage'][0,:,:6],db['stage'][1,:,:6])
        out=private('wrist_'+str(i),dict(pixels=torch.from_numpy(cue)))
        records.append(dict(row,wrist_sha=digest(cue),side_hash=out,wrist_reproduction_max=discrepancy))
        print(i,row['window'],len(h),discrepancy,flush=True)
    assert len(records)==len(prior['logs']) and check_lock()==lock
    verify(s)
    save('field_index',dict(lock=lock,references=HASHES,logs=records))
    print('done',flush=True)
if __name__=='__main__':build(Path(sys.argv[1]),list(map(Path,sys.argv[2:])))
