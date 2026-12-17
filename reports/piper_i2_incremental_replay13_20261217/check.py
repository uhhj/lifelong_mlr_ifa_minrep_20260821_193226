"""Independent uncached checks on key windows, including every checkpoint."""
from replay import *
@torch.inference_mode()
def check():
    torch.cuda.set_per_process_memory_fraction(.50)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    m=read(Path('manifest.json'))
    z=np.load('local_results.npz')
    data=[loadcase(p) for p in cases]
    p=next(v for v in PROFILES.values() if v.get('incremental_i2') and v['epoch']==1)
    core=inc.Core(p)
    assert all(sha(station/k)==v for k,v in m['station'].items())
    assert [sha(p)for p in cases]==m['logs']
    assert [sha(p.with_suffix('')/'inputs.jsonl')for p in cases]==m['inputs']
    sample={}
    for e in epochs:
        file=train/f'epoch{e:03d}.pt'
        assert sha(file)==m['epochs'][str(e)]['hash']
        weights=torch.load(file,weights_only=True,map_location='cpu',mmap=True)['decoder']
        for key,module in [('temporal_transformer',core.net.temporal_transformer),('policy_head',core.net.policy_head.head)]:
            module.load_state_dict({k.split('.',1)[1]:v for k,v in weights.items()if k.startswith(key+'.')},strict=True)
        err=[]
        for i,ids in enumerate([[60,104,124,139],[70,129,150,174],[75,90,126,133],
                [110,126,145,178,210,230,360,390,474,497,527,575,601]]):
            a,hist,root=data[i]
            for j in ids:
                h=hist[j]
                im=np.stack([np.stack(np.hsplit(cv2.imread(str(root/f['images']['model']))[:,:,::-1],2))for f in h['window']])
                query=dict(q=h['q'],state_rows=h['plan']['state_rows'])
                pred=core.predict_window(im,query,h['history'],list(range(8)))
                v=xyz(np.array([pred]))[0]-z[f'x{i}'][j]
                err.append([max(abs(v-z[f'e{e}_{i}'][j])),abs(pred[6]-z[f'e{e}_{i}w'][j])])
        sample[e]=dict(n=len(err),max_mm=np.max(err,axis=0).tolist())
        print(e,sample[e],flush=True)
    save('checks.json',sample)
if __name__=='__main__':check()
