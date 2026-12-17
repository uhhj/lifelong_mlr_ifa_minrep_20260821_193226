"""Position-matched swaps on archived single-window contexts."""
from stream import *
@torch.inference_mode()
def compare():
    model=M4()
    packed={k:list(series(k))for k in fieldkeys[::2]}
    selected={fieldkeys[0]:range(496,536,8),fieldkeys[2]:range(526,566,8)}
    out={}
    for k,indices in selected.items():
        other=next(j for j in selected if j!=k)
        source=episode(k)
        target=episode(other)
        model.reset()
        rows=[]
        f=next(logs.glob('20261217_'+other+'_*'+key+'.jsonl'))
        t,q,p,x,c,g,a,h=calc(f)
        for i,frames,st,q,hit,ref,t0 in packed[k]:
            if i>max(indices):break
            if i in indices:
                j=int(480+np.linalg.norm(x[480:565]-fk(q[:6])[0],axis=1).argmin())
                swap=rgb(f,h[j])
                ids=np.array([m['second'][-1]for m in train])
                dist=np.linalg.norm(positions(ids)-fk(q[:6])[0],axis=1)
                near=[ids[n]for n in np.argsort(dist)if not gap[ids[n]-7:ids[n]].any()][:5]
                variants=[('other_top',0,swap),('other_wrist',1,swap)]+[
                    ('demo_wrist',1,images[v-7:v+1])for v in near]
                record=dict(i=i,j=j)
                mem=model.base.memory
                z=(mem.prior.copy(),mem.total,mem.previous,mem.last,model.base.cube.tail,
                    model.low,list(model.widths),model.prev)
                for tag,idx,data in variants:
                    sample=frames.copy()
                    sample[:,idx]=data[:,idx]
                    val=model.predict_block(sample,st,q)
                    record.setdefault(tag,[]).append([int((~model.original).sum()),int((val[:,6]==55).sum())])
                    (mem.prior,mem.total,mem.previous,mem.last,model.base.cube.tail,
                        model.low,widths,model.prev)=z
                    model.widths=deque(widths,maxlen=5)
            pred=model.predict_block(frames,st,q)
            if i in indices:
                record['original']=[[int((~model.original).sum()),int((pred[:,6]==55).sum())]]
                rows.append(record)
            for off in hit:model.acknowledge(off)
        out[k]={n:np.array([row[n]for row in rows]).sum((0,1)).tolist()
             for n in ('other_top','other_wrist','demo_wrist','original')}
    return out
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.23)
    dump('swaps.json',compare())
    print('done',flush=True)
