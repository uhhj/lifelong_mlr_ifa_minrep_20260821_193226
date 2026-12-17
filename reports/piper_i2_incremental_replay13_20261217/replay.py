"""Offline image replay. Arguments are console folder, training folder, then four logs."""
import sys,json,hashlib,time
from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2,torch
station,train,*cases=map(Path,sys.argv[1:])
sys.path.insert(0,str(station))
import i2_incremental as inc
from runner import PROFILES
from i2_m6_motion import split_goal
from i1_eef_ik import fk

epochs=[1,2,3,5,7,10,15,20,30,40,50,70,100]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(l)for l in p.read_bytes().splitlines()if l]
def save(name,data):Path(name).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
def xyz(q):return fk(q[:,:6])[0]

class CacheCore(inc.Core):
    def _prepare_step(self):
        # Retain the unexpanded frozen input, including state, in device memory.
        def capture(module,args):
            self.frozen=torch.empty_like(args[0])
            self.frozen.copy_(args[0])
        hook=self.net.temporal_transformer.register_forward_pre_hook(capture,prepend=True)
        super()._prepare_step()
        hook.remove()

def decoder_graph(core):
    net=core.net
    def forward():
        with torch.autocast('cuda',dtype=torch.bfloat16):
            feat=net.temporal_transformer(core.frozen)[:,-4]
        return net.policy_head(feat.float())
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):forward()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):core.values=forward()
    core.graph=graph

def loadcase(p):
    a=[r for r in rows(p) if r.get('sent')]
    root=p.with_suffix('')
    hist={h['stamp']:h for h in rows(root/'inputs.jsonl')}
    inputs=[hist[r['stamp']]for r in a]
    assert all(len(h['window'])==len(h['history'])==len(h['plan']['state_rows'])==8 and not h['plan']['missing_state_indices'] for h in inputs)
    for h in inputs:
        assert [z['stamp']for z in h['window']]==h['history']
        assert np.all((np.diff(h['history'])>0)&(np.diff(h['history'])<=50000000))
    return a,inputs,root

@torch.inference_mode()
def run():
    torch.cuda.set_per_process_memory_fraction(.5)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    data=[loadcase(p)for p in cases]
    assert [len(a) for a,_,_ in data]==[174,188,134,704]
    summary=dict(logs=[sha(p)for p in cases],inputs=[sha(root/'inputs.jsonl')for _,_,root in data],
        n=[len(a)for a,_,_ in data],epochs={},station={k:sha(station/k)for k in
        ['profiles.json','i2_incremental.py','runner.py','mlr_ifa_policy.py','i2_m6_motion.py','i2_cube_m3.py','i1_eef_ik.py']})
    done=read(train/'done.json')
    assert sha(train/'history.json')==done['history']
    audit=read(train/'history.json')
    profile=next(v for v in PROFILES.values()if v.get('incremental_i2') and v['epoch']==1)
    assert done['parent']==profile['incremental_i2']['parent']
    inc.Core=CacheCore
    model=inc.I2Incremental(profile)
    c=model.core
    frozen=[]
    arr={}
    for i,(a,inputs,root) in enumerate(data):
        arr[f'q{i}']=np.array([r['q']for r in a])
        arr[f'x{i}']=xyz(arr[f'q{i}'])
        arr[f't{i}']=np.array([(r['stamp']-a[0]['stamp'])/1e9 for r in a])
        arr[f'cmd{i}']=np.array([r['sent'][6] for r in a])
    for epoch in epochs:
        start=time.time()
        cp=train/f'epoch{epoch:03d}.pt'
        h=sha(cp)
        ck=torch.load(cp,weights_only=True,map_location='cpu',mmap=True)
        assert ck['epoch']==epoch and ck['updates']==457*epoch and ck['parent']==done['parent']
        assert ck['task']=='I2' and ck['prompt']==profile['instruction']
        assert np.array_equal(np.asarray(ck['action_units'],np.float32),c.units)
        if epoch in (1,100):
            assert h==next(v['sha256']for v in PROFILES.values()if v.get('incremental_i2')and v['epoch']==epoch)
        for key,module in [('temporal_transformer',c.net.temporal_transformer),('policy_head',c.net.policy_head.head)]:
            module.load_state_dict({k.split('.',1)[1]:v for k,v in ck['decoder'].items()if k.startswith(key+'.')},strict=True)
        model.epoch=epoch
        if epoch==2:decoder_graph(c)
        record=dict(hash=h,mae=audit[epoch-1]['val']['I2']['mae'],jaw=audit[epoch-1]['val']['I2']['jaw_agree'],checks=[])
        summary['epochs'][epoch]=record
        at=0
        for i,(a,inputs,root) in enumerate(data):
            @lru_cache(maxsize=32)
            def rgb(name):
                im=cv2.imread(str(root/name))
                return np.stack(np.hsplit(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),2))
            model.reset_history()
            y=[];goals=[];stages=[];last=None
            for j,obs in enumerate(inputs):
                stamps=obs['history']
                pixels=np.stack([rgb(f['images']['model'])for f in obs['window']])
                seq=[tuple(f['cameras'][k]['sequence'] for k in ('external','wrist'))for f in obs['window']]
                query=dict(execution=1,q=obs['q'],state_rows=obs['plan']['state_rows'],mode_at_query='preview')
                if epoch!=1:c.frozen.copy_(frozen[at])
                v=model.predict_window(pixels,query,stamps,seq)
                if epoch==1:frozen.append(c.frozen.clone())
                at+=1
                stage=model.trace['m6_stage']
                last=split_goal(5 if v[6]<50 else 55,last,stage,30)
                stages.append(stage)
                goals.append(last)
                y.append(v)
            y=np.array(y)
            assert np.isfinite(y).all()
            if (epoch==1 and i<2) or (epoch==100 and i==2):
                delta=abs(y-np.array([r['p']for r in a]))
                record['checks'].append([len(a),float(delta.max()),int(sum(arr[f'cmd{i}']!=goals))])
            key=f'e{epoch}_{i}'
            arr[key]=xyz(y)-arr[f'x{i}']
            arr[key+'w']=y[:,6]
            arr[key+'g']=np.array(goals)
            arr[key+'s']=np.array(stages)
        assert at==1200
        print(epoch,round(time.time()-start,2),record['checks'],flush=True)
        save('manifest.json',summary)
        np.savez('local_results.npz',**arr)
    print('complete')
if __name__=='__main__':run()
