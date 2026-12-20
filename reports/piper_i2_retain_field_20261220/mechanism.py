"""Reduce physical-grip and counterfactual sensitivity windows to outcome statistics."""
from pathlib import Path
import json,sys,numpy as np
def get(data):
    result=[]
    for case in data['out']:
        for name in ('loaded','stalled'):
            selected=[z for z in case['probes']if z['test']==name]
            if not selected:continue
            d=np.asarray([z['d']for z in selected])
            result.append(dict(trial=case['i']+1,subset=name,n=len(d),mean=d.mean(0).round(4).tolist(),
                outward_over2=(d[:,:,1]<-2).sum(0).tolist(),down_over2=(d[:,:,2]<-2).sum(0).tolist(),
                max_abs_z=np.max(abs(d[:,:,2]),0).round(4).tolist()))
    return dict(measurements=result,center=data['gap'],shape=data['sensor'],
      order=['recorded','state_only','geometry_only','both'],unit='mm')
if __name__=='__main__':
    data=get(json.loads(Path(sys.argv[1]).read_bytes()))
    target=Path(sys.argv[2])
    if target.exists():assert json.loads(target.read_bytes())==data
    else:target.write_text(json.dumps(data,allow_nan=False,indent=1)+'\n')
    print('PASS',len(data['measurements']))
