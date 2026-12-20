"""Aggregate timing and positions of matching gripper events in the fixed I2 split."""
import sys,json,numpy as np,hashlib
from pathlib import Path
S=Path(sys.argv[1])
sys.path.insert(0,str(S))
from i1_eef_ik import fk
C=S.parent.parent/'offline_diagnostics/i2_ode_wrist_20261216/cache'
root=S.parent/'offline_training'
meta=json.loads((C/'metadata.json').read_bytes())
valid=np.load(C/'gripper_valid.npy').astype(bool)
command=np.load(C/'command.npy')[:,6]
q=np.load(C/'state.npy').astype(float)
pos=fk(q[:,:6])[0]
clock=np.load(C/'stamps_ns.npy')
gap=np.load(C/'gap_after.npy')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def run():
    assert sha(C/'metadata.json')==json.loads((root/'i2_e15_ready_20261218/preflight.json').read_bytes())['split_hash']
    out={}
    for sp,sz in [('train',50),('val',8),('test',8)]:
        series=[]
        for ep in meta['episodes']:
            if ep['split']!=sp:continue
            a,b=ep['start'],ep['stop']
            ids=np.flatnonzero(valid[a:b])+a
            events=ids[1:][np.diff(command[ids]>=50)]
            j,l=map(int,events[:2])
            assert command[j]<50<=command[l]
            m=np.arange(j,l)
            e=dict(close=pos[j].tolist(),start=pos[a].tolist(),release=pos[l].tolist(),
                gap_during=bool(gap[j:l].any()),close_width=float(q[j,6]),min_width=float(q[m,6].min()),
                last_closed=pos[l-1].tolist(),external_motion=float(pos[m,1].max()-pos[l-1,1]))
            for ms in [300,500,650,800,1000]:
                within=m[clock[m]-clock[j]<=ms*1.e6]
                stop=int(within[-1])
                k=int(within[np.argmax(pos[within,1])])
                e['ms'+str(ms)]=dict(peak=pos[k].tolist(),last=pos[stop].tolist(),
                       delta=(pos[stop]-pos[j]).tolist(),forward=pos[k,1]-pos[j,1],
                       min_width=q[within,6].min(),gap=bool(gap[j:stop].any()))
            for level in [25,20,16,15,14,13,12,10]:
                v=m[q[m,6]<level]
                if len(v):
                    k=int(v[0])
                    e[str(level)]=dict(xyz=pos[k].tolist(),delay=(clock[k]-clock[j])/1.e9,
                        approach=pos[k,1]-pos[j,1],gap=bool(gap[j:k].any()),width=q[k,6])
            series.append(e)
        assert len(series)==sz
        out[sp]=series
    keys=['metadata.json','gripper_valid.npy','command.npy','state.npy','stamps_ns.npy','gap_after.npy']
    out['hashes']={k:sha(C/k)for k in keys}
    print(json.dumps(out,allow_nan=False))
if __name__=='__main__':run()
