"""Continuity, timestamps and dispatched outputs for the two actual execution segments."""
from geometry import parse, np, n1, json, paths, show

def continuity(n):
    a,t,ts,q,p,u,m,w,targets,xyz,R,c=parse(n)
    rows={}
    with (paths[n].with_suffix('')/'inputs.jsonl').open('rb') as h:
        for line in h:
            if b'"mode_at_query": "execute"' in line:
                z=json.loads(line)
                rows[z['stamp']]=z
    x=[rows[r['stamp']]for r in a]
    cams=['external','wrist']
    seq=np.array([[[v['cameras'][k]['sequence']for k in cams]for v in z['window']]for z in x])
    stamps=np.array([z['history']for z in x])
    assert seq.shape==(len(a),8,2) and stamps.shape==(len(a),8)
    assert np.array_equal(stamps[:,-1],np.array([z['stamp']for z in a]))
    gaps=np.diff(stamps,axis=1)/1.e6
    def spec(v):return n1(np.percentile(v,[0,50,95,100]),3)
    return dict(steps=len(a),irregular_camera_windows=np.sum(np.any(np.diff(seq,axis=1)!=1,axis=1),0).tolist(),
        irregular_pair_steps=np.sum(np.diff(seq[:,-1],axis=0)!=1,axis=0).tolist(),
        history_gap_ms=spec(gaps),skew_ms=spec([abs(v['skew_ns'])/1.e6 for v in x]),
        image_to_send_ms=spec([(v['send_started_ns']-v['stamp'])/1.e6 for v in a]),
        missing_state=sum(any(z is None for z in r['plan']['state_rows']) for r in x),
        arm_feedback_age_at_image_ms=spec([(v['stamp']-v['feedback_ns']['joint_first_ns'])/1.e6 for v in a]),
        grip_feedback_age_at_image_ms=spec([(v['stamp']-v['feedback_ns']['gripper_ns'])/1.e6 for v in a]),
        usb_values=[r['pika_17_dispatch']['sent_mm']for r in a if r['pika_write_sent']])
if __name__=='__main__':show([continuity(n)for n in (0,1)])
