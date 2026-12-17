"""Build the first-stage dataset from the first 10 training demonstrations in index order."""
from encode import *
from aligned import similarity,ifa_loss
import random,math
def cached(k,sp):
    path=part(k,sp)
    assert sha(path)==read(OUT/'export.json')[path.stem]['sha256']
    return torch.load(path,map_location='cpu',weights_only=True,mmap=True)
def keep(n):
    order=sorted(range(n),key=lambda i:str(i)+'.pt')
    return random.Random(42).sample(order,math.ceil(n*.5))
def bank():
    assert sha(OUT/'windows.npz')==read(OUT/'index.json')['index_sha']
    train=[e for e in read(I2/'metadata.json')['episodes']if e['split']=='train'][:10]
    assert len(train)==10
    z=np.load(OUT/'windows.npz')['I2_train']
    chosen=[]
    for e in train:
        chosen.extend(np.flatnonzero((z[:,-1]>=e['start'])&(z[:,-1]<e['stop'])).tolist())
    assert len(set(chosen))==len(chosen)
    frames=cached(3,'train')
    ix=frames['index'][chosen]
    current={3:dict(language=[frames['feature'][ix[:,0],0]],agent=[frames['feature'][ix.flatten(),1]])}
    info=similarity(current)
    assert info['task_ids']==[3] and not info['selected_pairs']
    ids={'I2':chosen}
    save('train_ids.json',ids)
    save('pool.json',dict(counts=[0,0,0,len(chosen)],pairs=[],demos=10,
         ranks=[t['reverse_rank']for t in train],first_demo_sha=hashlib.sha256(json.dumps([e['episode_id']for e in train]).encode()).hexdigest(),
         masked=int((~frames['mask'][chosen]).sum()),hash=sha(OUT/'train_ids.json')))
    print('stage 1',read(OUT/'pool.json'),flush=True)
    return info,ids
if __name__=='__main__':bank()
