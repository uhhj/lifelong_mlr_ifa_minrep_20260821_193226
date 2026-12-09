"""Compare phase timing and nominal tool heights with each policy's 50 training episodes."""
import sys,json,math
import numpy as np
sys.path.insert(0,str(station))
from i1_eef_ik import fk
def read(p):return json.loads(p.read_bytes())
def quant(v):return [round(float(x),3) for x in np.percentile(v,[0,10,50,90,100])]
profiles=read(station/'profiles.json');r={}
for key in ('B1-Train50-D25-20261209','I1-Train50-D35-20261208'):
    subset=tools_dir/profiles[key]['dataset'];base=subset
    if key.startswith('I1'):
        base=PROJECT/'offline_diagnostics/i1_ode_v3_bc_20261207/cache'
    meta=read(base/'metadata.json')
    epids=None if key.startswith('B1') else set((subset/'train.txt').read_text().splitlines())
    episodes=[e for e in meta['episodes'] if e['split']=='train' and (epids is None or e['episode_id'] in epids)]
    out=dict(n=len(episodes),files=[p.name for p in base.glob('*.npy')])
    stamps_path=base/'stamps_ns.npy'
    q=np.load(base/'state.npy',mmap_mode='r');a=np.load(base/'command.npy',mmap_mode='r')
    valid=np.load(base/'gripper_valid.npy',mmap_mode='r');gap=np.load(base/'gap_after.npy',mmap_mode='r')
    timestamps=np.load(stamps_path,mmap_mode='r') if stamps_path.exists() else None
    out['timing_source']='stored monotonic timestamps' if timestamps is not None else 'nominal 30 frames/s'
    summary=[]
    for e in episodes:
        lo=e['start'];hi=e['stop'];v=valid[lo:hi];g=gap[lo:hi];rad=q[lo:hi,:6];width=a[lo:hi,6]
        def event(start,closed):
            return next((i for i in range(start,len(v)-2) if v[i:i+3].all() and not g[i:i+2].any() and np.all((width[i:i+3]<50)==closed)),None)
        c=event(0,True);o=event(c+3,False) if c is not None else None
        if c is None:continue
        t=lambda i: float(timestamps[lo+i]-timestamps[lo])/1e9 if timestamps is not None else i/30
        summary.append(dict(close_s=t(c),open_s=t(o) if o is not None else None,close_z=float(fk(rad[c])[0][2]),open_z=float(fk(rad[o])[0][2]) if o is not None else None,min_approach_z=float(fk(rad[:c+1])[0][:,2].min())))
    if summary:
        for k in summary[0]:
            arr=[row[k] for row in summary if row[k] is not None];out[k]=dict(n=len(arr),p0_p10_p50_p90_p100=quant(arr))
    r[key]=out
print(json.dumps(r,ensure_ascii=False))
