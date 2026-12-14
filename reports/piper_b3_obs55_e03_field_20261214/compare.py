"""Offline paired arm and intent comparison. Archived observations stay fixed."""
import cv2,torch
import numpy as np
from pathlib import Path
import sys,json
import four as a

@torch.inference_mode()
def compare(station):
    a.setup(station)
    from b3_state5_policy import DrawerPredictor
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    profiles=a.read(station/'profiles.json')
    old='B3-Drawer-J35-OBS35-20261213'
    results=[]
    for name in (a.key,old):
        live=DrawerPredictor(profiles[name])
        post=live.post
        allruns=[]
        for f in a.sel:
            ev,b,c=a.get(f)
            root=f.with_suffix('')
            blocks=[]
            for i,z in enumerate(c):
                p=z['plan']
                if p['policy_stage']!='post' or not p['recomputed'] or i>=132:continue
                ims=[]
                for w in z['window']:
                    im=cv2.imread(str(root/w['images']['model']))
                    ims.append(np.stack(np.split(im[:,:,::-1],2,axis=1)))
                rgb=np.ascontiguousarray(np.stack(ims).transpose(0,1,4,2,3)[None])
                hist=[y['plan']['jaw_intent'] in ('CLOSE','HOLD') for y in c[:i]]
                q=np.array(z['q'])
                def predict(width=None):
                    post.close_history.clear()
                    post.close_history.extend(hist)
                    post.rows=np.array(p['state_rows'],dtype='f')
                    if width is not None:post.rows[-1,6]=width
                    goal=post._rollout(rgb,q,q)
                    np.testing.assert_allclose(post.block_prior,p['prior_close_features'],atol=1e-6)
                    if width is None:
                        assert p['jaw_plan']==post.intents
                        if name==a.key:
                            for j in range(min(8,len(b)-i)):
                                if c[i+j]['plan']['chunk_stamp']!=p['chunk_stamp']:break
                                expected=np.array(c[i+j]['p'])
                                np.testing.assert_allclose(goal[c[i+j]['plan']['offset']],expected,atol=1e-5,rtol=0)
                    end=(a.p3(goal)[-1]-a.p3(q[None])[0])
                    return [a.vec(end),''.join(x[0] for x in post.intents)]
                actual=predict()
                rec=dict(step=i+1,mm=round(float(q[6]),2),actual=actual)
                if name==a.key:
                    rec['at_13_7']=predict(13.7)
                blocks.append(rec)
            allruns.append(blocks)
        results.append(allruns)
        del post,live
    for cur,prior in zip(*results):
        for b,r in zip(cur,prior):
            assert b['step']==r['step'] and b['actual'][1]==r['actual'][1]
            b['old']=r['actual'][0]
    return results[0]
if __name__=='__main__':
    print(json.dumps(compare(Path(sys.argv[1]))))
