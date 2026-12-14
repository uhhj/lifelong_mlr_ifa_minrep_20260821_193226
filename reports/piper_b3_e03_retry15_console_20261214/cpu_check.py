"""Independent CPU load and read-only trajectory run when CUDA resources are occupied."""
from pathlib import Path
import json,sys,torch,cv2,numpy as np
from stage import read,save,KEY,PKG
from verify import ROOT,frun15,arrays

@torch.inference_mode()
def main(station):
    sys.path.insert(0,str(station))
    from b3_retry15.transfer import RetryPredictor
    from transfer import RetryPredictor as Original
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    p=read(station/'profiles.json')[KEY]
    obj=RetryPredictor(p,device='cpu')
    ref=Original(p,device='cpu')
    assert obj.targets.tolist()==[55,15,15,55]
    assert all(torch.equal(v,ref.model.state_dict()[k]) for k,v in obj.model.state_dict().items())
    assert all(torch.equal(v,ref.post.model.state_dict()[k]) for k,v in obj.post.model.state_dict().items())
    assert all(np.array_equal(v,ref.config[k]) for k,v in obj.config.items())
    print('identical J35/E03 and correction parameters',flush=True)
    cache,marks,axes=arrays(station)
    imgs,q,ids=[np.load(cache/(n+'.npy'),mmap_mode='r') for n in ['images','state','test']]
    windows=[]
    for m in marks:
        if m['split']!='test':continue
        obj.reset_history();ref.reset_history()
        bases=ids[(ids>=m['start'])&(ids<m['stop'])]
        paths=0
        for v in bases:
            i=int(v)
            inp=imgs[i-7:i+1].transpose(0,1,3,4,2)
            qs=q[i-7:i+1].tolist()
            query=dict(mode_at_query='preview',execution=0,q=qs[-1],previous_sent=None,previous_stamp=None,state_rows=qs)
            # Both models see the same ordered inputs. No live device or worker.
            times=[int(j)*33333333 for j in range(i-6,i+2)]
            seq=[(j,j) for j in range(i-6,i+2)]
            left=obj.predict_window(inp,query,times,seq)
            right=ref.predict_window(inp,query,times,seq)
            assert left==right and np.isfinite(left).all() and obj.trace['grasp']==ref.trace['grasp']
            paths+=int(obj.trace['recomputed'])
        windows.append(dict(rank=m['rank'],windows=int(len(bases)),blocks=paths))
        print(windows[-1],flush=True)
    assert len(windows)==8 and sum(x['windows'] for x in windows)==1473
    save(ROOT/'cpu_check.json',dict(windows=windows,exact=True))
    print('CPU OK')
if __name__=='__main__':main(Path(sys.argv[1]))
