"""Passive input check at the measured idle aperture, with retained camera observations."""
import sys,json,numpy as np,torch
from build import I,D,KEY,write,read
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import runner
torch.set_num_threads(2)
p=runner.PROFILES[KEY]
predictor=runner.load_policy(p)
cache=I/'cache'
episodes=read(cache/'metadata.json')['episodes']
q,images,ts,ids=[np.load(cache/(name+'.npy'),mmap_mode='r')for name in ('state','images','stamps_ns','test')]
sample=float(sys.argv[2])
rows=[]
for e in episodes:
    if e['split']!='test':continue
    i=int(np.min(ids[(ids>=e['start'])&(ids<e['stop'])]))
    stamps=ts[i-7:i+1].tolist()
    indices=[(j,j)for j in range(i-7,i+1)]
    x=images[i-7:i+1].transpose(0,1,3,4,2)
    resp={}
    first=[]
    for key,width in [('as_recorded',None),('idle',sample),('open',55.)]:
        history=q[i-7:i+1].copy()
        if width is not None:history[:,6]=width
        predictor.reset_history()
        query=dict(q=history[-1].tolist(),state_rows=history.tolist(),mode_at_query='preview',execution=0)
        output=predictor.predict_window(x,query,stamps,indices)
        assert predictor.trace['ready'] and predictor.trace['policy_stage']=='J35'
        first.append(predictor.chunk[:,:6].copy())
        resp[key]=[output[6],int(np.sum(predictor.chunk[:,6]==5))]
    diff=np.array(first)-first[0]
    rows.append(dict(rank=e['reverse_rank'],goals=resp,max_delta_deg=np.rad2deg(abs(diff)).max((1,2)).round(4).tolist()))
assert len(rows)==8
write(D/'aperture.json',dict(measured_mm=sample,windows=rows))
print('PASS')
