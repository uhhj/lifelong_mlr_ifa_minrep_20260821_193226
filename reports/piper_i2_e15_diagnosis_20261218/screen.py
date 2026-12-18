"""Retrospective frozen-checkpoint screen for the I2 push and return only.
No training, no deployment. Rank original 13 epochs by validation episodes.
"""
from archived import *
import torch,cv2,copy
from functools import lru_cache
station=Path(sys.argv[1])
sys.path.insert(0,str(station))
sys.path.insert(0,str(PREV))
from replay import CacheCore,PROFILES,xyz,decoder_graph
sys.path.insert(0,str(CHAIN))
from chain_utils import setup,audit,details,load

def make_segments(sp,paths):
    if sp=='field':
        for i,a,h in get_logs(paths):
            if i<3:continue
            folder=paths[i].with_suffix('')
            @lru_cache(maxsize=36)
            def rgb(name):
                im=cv2.imread(str(folder/name))
                return np.stack(np.hsplit(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),2))
            def frame(j):
                o=h[j]
                return np.stack([rgb(r['images']['model'])for r in o['window']]),dict(q=o['q'],state_rows=o['plan']['state_rows'],history=o['history'])
            m=read(ROOT/'interventions.json')[i]['motion']
            q=np.array([r['q'] for r in a]);g=np.array([r['sent']for r in a])
            ids=np.arange(m['push_start']-9,min(m['push_end']+36,len(q)-6))
            yield i,m['push_start'],m['push_end'],ids,q,g,frame
    else:
        d=details(sp)
        q=np.load(CACHE/'state.npy').astype(float)
        g=np.load(CACHE/'command.npy').astype(float)
        img=np.load(CACHE/'images.npy',mmap_mode='r')
        gap=np.load(CACHE/'gap_after.npy')
        tm=np.load(CACHE/'stamps_ns.npy')
        for i,(k,e,_) in enumerate(d['es']):
            jj=d['j'][k];start=int(e[3]);stop=int(jj[-1])+1
            y=xyz(q[start:stop])[:,1]
            peak=int(np.argmax(y-np.minimum.accumulate(y)))
            low=int(np.argmin(y[:peak+1]))
            ids=jj[(jj>=low+start-9)&(jj<peak+start+36)&(jj+6<stop)]
            ids=ids[~gap[ids[:,None]+np.arange(6)].any(1)]
            index={j:d['idx'][x]for x,j in zip(k,jj)}
            def frame(j):
                ix=index[j]
                assert np.all(np.diff(ix)==1)
                return img[ix].transpose(0,1,3,4,2),dict(q=q[j].tolist(),state_rows=q[ix].tolist(),history=tm[ix].tolist())
            yield i,low+start,peak+start,ids,q,g,frame

def score(parts,core):
    episodes=[];fwd=[];back=[];totals={}
    for group in parts:
        labels,items=group
        result=[]
        for x in items:
            core.frozen.copy_(x)
            core.graph.replay()
            result.append(core.values[0,:7].clone())
        pred=labels['q']+torch.stack(result).cpu().numpy()*core.units
        delta=xyz(pred)-xyz(labels['q'])
        y=delta[:,1];lat=np.linalg.norm(delta[:,[0,2]],axis=1)
        l2=np.linalg.norm(xyz(pred)-xyz(labels['target']),axis=1)
        output={}
        for k in ('push','retract','start','turn'):
            sign=-1 if k in ('retract','turn')else 1
            ids=labels[k]
            n=int(ids.sum())
            if n:
                choose=y[ids]*sign
                ok=int((choose>0).sum());axis=int((choose>lat[ids]).sum())
                # Push demands axis alignment; the free return can curve.
                if k=='push':fwd.append(axis/n)
                if k=='retract':back.append(ok/n)
                output[k]=[n,ok,axis,rounded(l2[ids].mean())]
                totals[k]=np.array([n,ok,axis,float(l2[ids].sum())])+totals.get(k,np.zeros(4))
        episodes.append(output)
    metric=.65*float(np.mean(fwd))+.35*float(np.mean(back))
    return dict(score=metric,episodes=episodes,
        totals={k:list(map(int,v[:3]))+[rounded(v[3]/v[0])]for k,v in totals.items()})
def windows(sp,paths,core):
    records=[]
    for i,base,peak,ids,q,target,frame in make_segments(sp,paths):
        orig=xyz(q[ids]);y=xyz(q[ids+6])[:,1]-orig[:,1];past=orig[:,1]-xyz(q[ids-6])[:,1]
        masks=dict(push=(ids>=base)&(ids<peak)&(y>4),retract=(ids>=peak)&(y< -4),
            start=(ids>=base-6)&(ids<base+9)&(y>4)&(past<=0),turn=(ids>=base)&(y< -4)&(past>0))
        subset=np.logical_or.reduce(list(masks.values()))
        group={k:mask[subset]for k,mask in masks.items()}
        group.update(q=q[ids[subset]],target=target[ids[subset]])
        frozen=[]
        for j in ids[subset]:
            pixels,obs=frame(j)
            core.predict_window(pixels,obs,obs['history'],list(range(8)))
            frozen.append(core.frozen.clone())
        records.append((group,frozen))
    return records
def install(core,epoch):
    path=INC/f'epoch{epoch:03d}.pt'
    assert sha(path)==read(PREV/'manifest.json')['epochs'][str(epoch)]['hash']
    ck=load(path)
    assert ck['epoch']==epoch and ck['updates']==457*epoch and ck['task']=='I2'
    for key,module in [('temporal_transformer',core.net.temporal_transformer),('policy_head',core.net.policy_head.head)]:
        module.load_state_dict({k.split('.',1)[1]:v for k,v in ck['decoder'].items()if k.startswith(key+'.')},strict=True)

@torch.inference_mode()
def main():
    validate();setup();audit();cv2.setNumThreads(1)
    prof=copy.deepcopy(next(v for v in PROFILES.values()if v.get('incremental_i2') and v['epoch']==1))
    cp=INC/'epoch015.pt';paths=list(map(Path,sys.argv[2:]))
    prof.update(epoch=15,updates=6855,checkpoint=str(cp.relative_to(station.parent)),sha256=sha(cp))
    result={}
    core=CacheCore(prof)
    # Keep the camera graph and the frozen-feature graph separate.
    original_graph=core.graph;original_values=core.values
    decoder_graph(core)
    decode_graph=core.graph;decode_values=core.values
    for sp in ['val','test','field']:
        epochs=[1,2,3,5,7,10,15,20,30,40,50,70,100]if sp=='val'else sorted(set([15,winner]))
        core.graph=original_graph;core.values=original_values
        parts=windows(sp,paths,core)
        core.graph=decode_graph;core.values=decode_values
        result[sp]={}
        for epoch in epochs:
            install(core,epoch)
            r=score(parts,core)
            if epoch==15:
                prev=read(ROOT/'push_review.json')[sp]
                for o,x in zip(prev,r['episodes']):
                    for tag in ('stroke','retract','start','turn'):
                        a=o['motion'][tag];b=x.get('push'if tag=='stroke'else tag,[0,0])
                        assert [a['n'],a['modal']]==b[:2],(sp,tag,a,b)
            print(sp,epoch,round(r['score'],4),r['totals']['push'])
            result[sp][epoch]=r
        if sp=='val':
            winner=result['selected']=max(epochs,key=lambda n:result['val'][n]['score'])
            print('chosen',winner)
        dump('screen.json',result)
    validate()
    print('done')
if __name__=='__main__':main()
