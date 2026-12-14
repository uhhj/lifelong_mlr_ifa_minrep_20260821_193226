"""Assemble and smoke-test a standalone predictor, outside the active profile registry."""
from pathlib import Path
import sys,json,hashlib
from extract_pose import read,sha,ROOT
PREFIX='B3-Drawer-J35-OBS55-P0-E03-'
def factory(station,mm):
    # Use each original J35/E03 profile, including its existing Pika target pair.
    sys.path.insert(0,str(station))
    from transfer import RetryPredictor
    source=read(station/'profiles.json')[PREFIX+str(mm)+'-20261214']
    return RetryPredictor(source,bundle=ROOT/'candidate.npz')
def smoke(station):
    import torch,numpy as np,cv2
    torch.set_num_threads(2);cv2.setNumThreads(1)
    info=read(ROOT/'locked.json')
    assert sha(ROOT/'candidate.npz')==info['weight_sha']
    original=read(ROOT/'before.json')
    assert all(sha(station.parents[1]/n)==s for n,s in original.items())
    assert all(sha(ROOT/k)==s for k,s in info['source'].items())
    smoke=[]
    for mm in (15,12):
        model=factory(station,mm)
        assert model.targets.tolist()==model.post.targets.tolist()==[55,mm,mm,55]
        assert model.config['weights'].shape==(384,48)
        assert not model.handoff_pending and not model.in_post and not model.returning
        from i1_schedule import seq_of,stamp_of
        from replay import rows
        f=next(p for p in sorted((station.parent/'policy_runs').glob('20261214_*_'+PREFIX+str(mm)+'-20261214.jsonl'))
             if any(x.get('sent') for x in rows(p)))
        archive=f.with_suffix('')
        data=next(z for z in rows(archive/'inputs.jsonl') if z.get('mode_at_query')=='execute')
        seq=[];pix=[]
        for frame in data['window']:
            pix.append(np.stack(np.split(cv2.imread(str(archive/frame['images']['model']))[:,:,::-1],2,axis=1)))
            seq.append(tuple(frame['cameras'][v] for v in ['external','wrist']))
        query=dict(q=data['q'],mode_at_query='preview',execution=0,previous_sent=None,previous_stamp=None,state_rows=data['plan']['state_rows'])
        target=model.predict_window(np.stack(pix),query,list(map(stamp_of,seq)),list(map(seq_of,seq)))
        assert np.allclose(data['p'],target,atol=1e-5,rtol=0)
        smoke.append(dict(mm=mm,stage=model.trace['policy_stage'],first_matches=True,transport='Pika USB 0x17'))
        del model
    paths=['transfer.py','grasp.py','extract_pose.py','fit.py','replay.py','probe.py','validate2.py','package.py']
    manifest=dict(base=read(station/'profiles.json')[PREFIX+'15-20261214']['sha256'],
       residual=info['weight_sha'],unchanged=len(original),source_hashes={k:sha(ROOT/k) for k in paths},smoke=smoke)
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('OK',smoke)
if __name__=='__main__':smoke(Path(sys.argv[1]))
