"""Read-only field audit, 2026-12-17. Usage: python audit.py CONSOLE_DIR."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import datetime as dt
s=Path(sys.argv[1])
logs=s.parent/'policy_runs'
tools_dir=s.parent
sys.path.insert(0,str(s))
from i1_eef_ik import fk
def rows(p):return [json.loads(l)for l in p.read_text().splitlines() if l]
def ex(R):return [r for r in R if r.get("sent")]
def mat(A,k='q'):return np.array([r[k] for r in A])
def xyz(q):return fk(q[:,:6])[0]
cache=tools_dir.parent/'offline_diagnostics/i2_ode_wrist_20261216/cache'
state=np.load(cache/'state.npy');cmd=np.load(cache/'command.npy')
eps=[v for v in json.loads((cache/'metadata.json').read_bytes())['episodes'] if v['split']=='train']

def rounded(x):return np.asarray(x).round(3).tolist()
def info(p):
    R=rows(p);A=ex(R)
    result=dict(window=p.name[9:15],n=len(A),digest=hashlib.sha256(p.read_bytes()).hexdigest(),stop=R[-1]['detail'])
    if not A:return result
    t=next(r['mono_ns']for r in R if r['event']=='start')
    timer=lambda r:round((r['mono_ns']-t)*1e-9,3)
    start=dt.datetime.fromtimestamp((R[0]['wall_ns']+t-R[0]['mono_ns'])/1e9,dt.timezone(dt.timedelta(hours=8)))
    q=mat(A);X=xyz(q)
    V=xyz(mat(A,'p'))-X
    U=xyz(mat(A,'sent'))-X
    i=next(j for j,r in enumerate(A)if r['sent'][6]==5)
    D=np.diff([x['stamp'] for x in A])/1e6
    end=rows(p.with_suffix('')/'inputs.jsonl')[-1]
    result.update(start=start.strftime('%H:%M:%S'),duration=timer(R[-1]),first_close=i,
        initial_xyz=rounded(X[0]),initial_deg=rounded(np.rad2deg(q[0,:6])),initial_width=q[0,6],
        close_xyz=rounded(X[i]),close_deg=rounded(np.rad2deg(q[i,:6])),
        min_width_sent=round(float(q[:,6].min()),3),max_y_mm=round(float(X[:i+1,1].max()),2),
        last_input_mm=round(end['q'][6],3),last_sent_feedback_mm=round(A[-1]['measured_at_send'][6],3),
        max_gap_ms=round(float(max(D)),2),gaps_at_s=[timer(A[j+1]) for j in np.where(D>50)[0]],
        early_usb=[[timer(r),r['sent'][6],round(r['p'][6],3)]for r in A[:i+60]if r.get('pika_write_sent')])
    if i+48<len(A):
        b=slice(i+18,i+48)
        result.update(post_close=dict(frames=30,from_s=timer(A[i+18]),to_s=timer(A[i+47]),
            raw_mean_mm=rounded(V[b].mean(0)),sent_mean_mm=rounded(U[b].mean(0)),
            raw_out=int(sum(V[b,1]<0)),sent_out=int(sum(U[b,1]<0)),
            actual_delta=rounded(X[i+47]-X[i+18]),widths=rounded(q[[i+18,i+47],6]),
            median_current_ma=int(np.median([r['gripper_at_image']['current_ma']for r in A[b]]))))
    return result

def field(k):return next(logs.glob(f'20261217_{k}_*I2-*.jsonl'))
j=np.array([e['start']+np.argmax(cmd[e['start']:e['stop'],6]<50)for e in eps])
assert len(j)==50
pos=xyz(state)
print(json.dumps(dict(
    runs=[info(field(k))for k in ('222321','222502','222614','222736','222854','205040')],
    demo_close_xyz_p10_50_90=rounded(np.percentile(pos[j],[10,50,90],axis=0)),
    demo_delta_y_45_p10_50_90=rounded(np.percentile(pos[j+45,1]-pos[j,1],[10,50,90])),
    demo_45_out=int(sum(pos[j+45,1]<pos[j,1])),
    demo_width_18_median=round(float(np.median(state[j+18,6])),2)),
    ensure_ascii=False,allow_nan=False))
