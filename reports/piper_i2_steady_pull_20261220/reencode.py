"""Paired eight-frame replay from the private logs. No control process."""
from freeze_pull import *
from ready_predictor import I2Ready
from functools import lru_cache
import cv2,gc
cv2.setNumThreads(1)
SOURCES=[["20261220_150317","884f7dd15e6f9e2a789c3af1f4ae85193c853596d6be03cc91e099080fc0a921","693377500515b8500dc9246a38649fee86f697c4b336cdabe410899e290b1dd9",261],["20261220_150417","91fa7c3f0b7b20f5b2eb8ceac0a0ccce9986b8a78d05d7d055c6e6330aafacfa","112b61053b10cd26238d3a09d1c0a74f403e48affc81d5587f6906aee9cdd216",214],["20261220_150631","12c0698faa8936d82c4e780bc1e8c7053e3cfcca82e8ddadbc36646f7d5c76a1","99d816180133a25b1d5716308590ac5240b1adb06fdd8cc00003054e71079e57",172],["20261220_150738","3efd0e60c8d559e5a667f9f1f6bf9892879b3d336451018678f9ebc040744b6e","40442ba4fbd108de4b1c177c6c6f37f4e64b2f1d9cb228b18f9b230e09057c71",278],["20261220_150902","7de73f987d4501ab04a925b10ff9b2ef35d69719e26348182746270215252608","88cf01608759a882e6d01cbde1e06824fc5a50129c00bf4cc0eb714d2057774d",203],["20261217_205040","2ad79024a0e189dcd604eb7c84004b834d960a9f37aa7403551f533c2de1b9d3","c20cf143ba1eb5b81df1cf27253649ddb4e46874a2bc35de372144be9dcffd89",704]]
def file(i):
    stamp,f,g,n=SOURCES[i]
    log=next((WORK/'policy_runs').glob(stamp+'_*I2-*.jsonl'))
    inputs=log.with_suffix('')/'inputs.jsonl'
    assert sha(log)==f and sha(inputs)==g
    return log
def lines(f):return [json.loads(line)for line in f.open('rb') if line.strip()]
@lru_cache(maxsize=64)
def image(p):
    raw=cv2.imread(str(p))
    assert raw.shape==(144,384,3)
    x=np.stack(np.hsplit(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB),2))
    return x
class Recorded:
    def __init__(self,i):
        self.log=log=file(i)
        self.root=log.with_suffix('')
        self.execution=lines(log)
        self.sent=a=[v for v in self.execution if v.get('sent')]
        assert len(a)==SOURCES[i][3]
        self.initial=next(v for v in self.execution if v['event']=='start')
        by={v['stamp']:v for v in lines(self.root/'inputs.jsonl') if v.get('mode_at_query')=='execute'}
        self.records=[by[x['stamp']] for x in a]
    def payload(self,j):
        row=self.records[j];w=row['window']
        frames=np.stack([image(self.root/x['images']['model'])for x in w])
        ids=[tuple(x['cameras'][name]['sequence']for name in ['external','wrist'])for x in w]
        assert len(ids)==8 and (np.diff(ids,axis=0)==1).all()
        q=dict(q=row['q'],state_rows=row['plan']['state_rows'],execution=1,mode_at_query='execute')
        return frames,q,row['history'],ids

def edges(x):
    a=numpy(x);ids=np.r_[0,np.flatnonzero(a[1:]!=a[:-1])+1]
    return [[int(j),float(a[j])]for j in ids]
@torch.inference_mode()
def replay(i,model):
    b=Recorded(i)
    model.reset_history()
    predicted=[];ph=[];logits=[];mix=[];wt=[];lat=[];inp=[]
    for j,row in enumerate(b.sent):
        args=b.payload(j)
        g=model.predict_window(*args)
        tr=model.trace
        assert tr['ready'] and not tr['missing_state_indices']
        predicted.append(g);ph.append(tr['m6_stage']);logits.append(tr['jaw_logits'])
        mix.append(tr['component']);wt.append(tr['m5_weight'])
        lat.append(model.core.latent.clone())
        inp.append(tr['state_rows'][-1])
    assert np.isfinite(np.stack(predicted)).all()
    assert np.max(abs(np.asarray(inp)-np.asarray([r['q'] for r in b.sent])))<1.e-4
    qp=torch.as_tensor(np.array(predicted),dtype=torch.float64)
    return dict(z=torch.cat(lat).cpu(),q=torch.as_tensor(inp,dtype=torch.float32),
        phase=torch.as_tensor(ph),logits=torch.as_tensor(logits,dtype=torch.float64),p=qp,
        component=torch.as_tensor(mix),m5=torch.as_tensor(wt),hash=SOURCES[i][1])
def cache(which,i):
    a=load(D/('private_'+which+'_%d.pt'%i))
    assert a['hash']==SOURCES[i][1] and len(a['p'])==SOURCES[i][3]
    return a
def run(which='selected'):
    init()
    assert (D/(which+'.json')).exists()
    output={}
    profile=merge(which)
    for kind,config in [('baseline',P),(which,profile)]:
        model=I2Ready(config)
        result=[]
        for i,(tag,logh,ih,n) in enumerate(SOURCES):
            path=D/('private_'+kind+'_%d.pt'%i)
            a=replay(i,model)
            order=a['p'][:,6]
            info=dict(tag=tag,log_sha=logh,inputs_sha=ih,n=n,goal_edges=edges(order),
                 m5_weight_max=float(a['m5'].abs().max()))
            if kind=='baseline' and i<5:
                raw=Recorded(i)
                assert raw.execution[0]['policy']==P
                old=np.asarray([r['p']for r in raw.sent])
                err=np.abs(numpy(a['p'])-old)
                assert not err.any() and all(int(a['phase'][j])==v['i1_plan']['m6_stage']for j,v in enumerate(raw.sent))
                info.update(observed_max=float(err.max()))
            if kind!='baseline':
                baseline=cache('baseline',i)
                for key in ['z','q','phase','logits','m5']:
                    assert torch.equal(baseline[key],a[key]),key
                assert torch.equal(baseline['p'][:,6],order)
                info.update(jaw_differences=int((baseline['p'][:,6]!=order).sum()),
                       arm_differences=int((baseline['p'][:,:6]!=a['p'][:,:6]).any(1).sum()),
                       same_features=True,same_stage=True,same_logits=True)
            if not path.exists():pt(path.name,a)
            else:
                old=cache(kind,i)
                assert all(torch.equal(v,old[k])for k,v in a.items()if torch.is_tensor(v))
            info['hash']=sha(path)
            result.append(info)
            print(kind,i,n,info.get('observed_max'),info.get('jaw_differences'),flush=True)
        output[kind]=result
        del model
        gc.collect();torch.cuda.empty_cache()
    assert unchanged()
    save(which+'_reproduction.json',dict(replay=output,when=clock(),unchanged=unchanged(),peak_mib=torch.cuda.max_memory_reserved()//1048576))
if __name__=='__main__':run(*sys.argv[1:])
