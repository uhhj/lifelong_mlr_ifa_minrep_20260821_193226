"""Offline replay of one read-only session using its lossless pixels and timestamped states."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
import cv2
from prepare_mlr10 import KEYS
station=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(station))
import runner

log=Path(sys.argv[2]).resolve()
dest=Path(sys.argv[3]).resolve()
rows=lambda f:[json.loads(s) for s in f.read_text().splitlines()]
events=rows(log)
assert events[-1]['outcome']=='preview' and all(r['event']!='start' for r in events)
frames=log.with_suffix('')
live={r['stamp']:r for r in events if r['event']=='prediction'}
inputs=[r for r in rows(frames/'inputs.jsonl') if r['stamp'] in live]
assert len(inputs)==len(live)>0
latency=[(r['mono_ns']-r['stamp'])/1e6 for r in live.values()]
results=dict(source=events[0]['task'],source_count=len(live),initial_ms=latency[0],
             subsequent_range_ms=[min(latency[1:]),max(latency[1:])],tasks={})
cv2.setNumThreads(1)
torch.cuda.set_per_process_memory_fraction(.82)
for task,key in KEYS.items():
    policy=runner.load_policy(runner.PROFILES[key])
    same=0
    for sample in inputs:
        state=sample['plan']
        assert state['ready'] and not state['missing_state_indices']
        def decoded(f):
            path=frames/f['images']['model']
            a=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
            return np.stack(np.split(a,2,axis=1))
        pixels=np.stack([decoded(f) for f in sample['window']])
        seq=[tuple(f['cameras'][k]['sequence'] for k in ('external','wrist')) for f in sample['window']]
        q=dict(state_rows=state['state_rows'],q=sample['q'],state_feedback_ns=state['state_feedback_ns'])
        result=policy.predict_window(pixels,q,sample['history'],seq)
        assert len(result)==7 and np.isfinite(result).all() and policy.trace['task']==task
        if task=='B3':
            same+=int(result==live[sample['stamp']]['p'])
    results['tasks'][task]=dict(valid=len(inputs),reproduced_source=same if task=='B3' else None)
    print(task,results['tasks'][task],flush=True)
    del policy
dest.write_text(json.dumps(results,indent=2)+'\n')
