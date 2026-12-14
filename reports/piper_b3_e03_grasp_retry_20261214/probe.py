"""Causal release checks on unmodified real RGB windows. No actuation."""
from pathlib import Path
import time,json,sys
import numpy as np
import cv2,torch
from extract_pose import arrays,ROOT,read,sha
from replay import rows
@torch.inference_mode()
def probe(station):
    sys.path.insert(0,str(station))
    from transfer import RetryPredictor
    from grasp import route,appearance,distances
    from i1_schedule import seq_of,stamp_of
    cv2.setNumThreads(1);torch.set_num_threads(2)
    p=read(station/'profiles.json')['B3-Drawer-J35-OBS55-P0-E03-15-20261214']
    obj=RetryPredictor(p)
    logs=station.parent/'policy_runs'
    def source(label):
        src,=logs.glob('20261214_'+label+'_*_B3-Drawer-*.jsonl')
        b=[r for r in rows(src) if r.get('sent') and r['mode']=='execute']
        obs={r['stamp']:r for r in rows(src.with_suffix('')/'inputs.jsonl') if r['mode_at_query']=='execute'}
        def unpack(step):
            v=obs[b[step-1]['stamp']]
            w=v['window']
            px=np.stack([np.stack(np.split(cv2.imread(str(src.with_suffix('')/f['images']['model']))[:,:,::-1],2,axis=1)) for f in w])
            pairs=[tuple(f['cameras'][n] for n in ['external','wrist']) for f in w]
            return px,v,list(map(stamp_of,pairs)),list(map(seq_of,pairs))
        return b,unpack
    b,unpack=source('151930')
    target=obj.targets
    cent=obj.config['centroids']
    samples=[]
    for name,run in zip(['151624','151756','151930','152027','153359','153606','153656'],read(ROOT/'retry.json')):
        if not run['attempts']:continue
        _,window=source(name)
        step=run['attempts'][0]['step']
        pixels,v,_,_=window(step)
        samples.append((pixels,v['q'][6],run['mm']))
    good=[unpack(s)[0] for s in [245,256,275,300,320,350]]
    def cls(pix,w,mm,dx,dy):
        im=pix[:,0,21+dy:31+dy,85+dx:100+dx].astype(float)
        feat=np.median(im[:,:,:,0]-im[:,:,:,2],axis=2).reshape(8,5,2).mean(axis=2)
        return route(w,[55,mm],'RELEASE',True,np.median(feat,axis=0),cent)
    offsets=[[dx,dy,sum(cls(x,w,mm,dx,dy) for x,w,mm in samples),sum(cls(x,55,15,dx,dy) for x in good)]
             for dy in (-2,-1,0,1,2) for dx in (-2,-1,0,1,2)]
    assert offsets[12][2:]==[6,0]
    # Vary only the overhead stream, leaving the wrist and measured opening unchanged.
    # Release decision precedes the archived pause at step 130.
    result=[]
    for alt in ['recorded','opened_view','closed_jaw','still_holding','new_session','disjoint_only']:
        obj.reset_history()
        for step in range(1,132):
            pix,z,t,seq=unpack(step)
            q=z['q'].copy()
            history=z['plan']['state_rows']
            if step>=129 and alt in ('opened_view','disjoint_only'):pix[:,0]=good[1][:,0]
            if step==129 and alt=='closed_jaw':
                q[6]=15.
                history[-1][6]=15.
            if step==129 and alt=='still_holding':obj.last_intent='HOLD'
            prev=b[step-2]['sent'] if step>1 else q
            ack=b[step-2]['stamp'] if step>1 else None
            new_session=alt=='new_session' and step>=129
            query=dict(q=q,mode_at_query='execute',execution=2 if new_session else 1,
                previous_sent=prev,previous_stamp=ack,state_rows=history)
            out=obj.predict_window(pix,query,t,seq)
            if step==129 or step==131:
                tr=obj.trace
                result.append([alt,step,tr['policy_stage'],tr['prior_steps'],bool(tr['grasp'].get('retry')),bool(tr['grasp'].get('phase_preserved'))])
            if step==129 and alt not in ['recorded','disjoint_only']:break
    assert [v[:2] for v in result if v[4]]==[['recorded',129]]
    assert result[-1][2]=='post' and result[-1][-1]
    assert result[1][2]=='J35' and result[1][-1]
    assert any(r[:4]==['new_session',129,'J35',0] for r in result)
    report=dict(offsets=offsets,controls=result)
    (ROOT/'probe.json').write_text(json.dumps(report))
    print(report)
if __name__=='__main__':probe(Path(sys.argv[1]))
