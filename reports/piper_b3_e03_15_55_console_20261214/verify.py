"""Exercise the real window scheduler with archive inputs. No actuator is constructed."""
import sys,json
from pathlib import Path
import time
import numpy as np
import torch
import cv2
import hashlib
KEYS={'OBS':'B3-Drawer-J35-OBS55-P0-E03-15-20261214'}
J='B3-Drawer-J35-20261213'
P='B3-Drawer-JP0-10-20261213'
def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def inspect(station,work):
    diag=station.parents[1]/'offline_diagnostics'
    root=diag/'b3_drawer_state5_20261213'
    staged=diag/'b3_drawer_staged_20261213'
    sys.path[:0]=[str(root/'code'),str(staged),str(diag/'b3_drawer_j_p0_20261213')]
    from field_staged import field_data, prep, predict_lanes, load_branch, NAMES, model
    from train_p0 import memory
    from score5 import common, predict
    import train5 as tr
    # The experiment and the console both have runner.py. Import the console by location.
    sys.modules.pop("runner",None)
    sys.path.insert(0,str(station))
    import runner
    assert Path(runner.__file__).resolve()==(station/'runner.py').resolve()
    from catalog import outside_start
    from i1_eef_ik import fk
    from b3_state5_policy import INTENTS
    from pika_usb17 import POSITION
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    ds=tr.Dataset("J")
    front=model(ds,False)
    base=model(ds,True)
    cache=common.Cache(tr.OLD/'cache')
    refs=prep(field_data(ds),front,base,field=True)
    expected=np.array([55.,15.,15.,55.])
    gold=read(staged/'scores/field.json')['results']
    experiment=diag/'b3_obs55_p0_20261214'
    lock=read(experiment/'delay/locked.json')
    assert lock['epoch']==3 and lock['weight']=='cfc407fd60fa6ecd5ccb1e7ff938f9eccf47217d4503f55f634aacbd3195fc41'
    meta=read(station/('verified-B3-Drawer-J35-OBS35-20261213.json'))
    print("archives ready",flush=True)
    # Original single-model profiles use their unchanged, single-graph path.
    for original,ref in [(J,front),(P,base)]:
        control=runner.load_policy(runner.PROFILES[original])
        assert control.post is None
        im=refs[0]['images'](0)
        q=refs[0]['q'][0]
        control.rows=np.repeat(q[None,:],8,axis=0)
        got=control._rollout(im[None].copy(),q,q)
        xyz,rot,cls=predict(ref,im[None],q[None],refs[0]['obs'][:1])
        assert np.max(np.linalg.norm(fk(got[:,:6])[0]-xyz[0],axis=-1))<.001
        assert np.array_equal(got[:,6],np.array([70.,30.,30.,70.])[cls[0]])
        del control
    for variant,key in KEYS.items():
        p=runner.PROFILES[key]
        live=runner.load_policy(p)
        assert live.graph is not None and live.post.graph is not None
        assert not live.close_windows and live.post.close_windows==(1,8,24,48)
        assert runner.uses_i1_pika_usb17(p) and not runner.uses_fixed_grip(key,p)
        assert np.array_equal(live.targets,expected) and np.array_equal(live.post.targets,expected)
        for width in (0.,15.,30.,50.,70.):
            assert [runner.pika_binary_goal(p,x,width) for x in [30,49.99,50,70]]==[15,15,55,55]
        assert all(POSITION[x][0]==0x17 for x in [15,55])
        post=model(ds,True)
        if variant=='OBS':
            load_branch(post,variant,35)
            ref_path=experiment/'delay/ema_003.pt'
            assert digest(ref_path)==lock['weight']==p['sha256']
            saved=torch.load(ref_path,map_location='cpu',weights_only=True)
            assert saved['epoch']==p['epoch']==3 and saved['updates']==p['updates']==963
            assert saved['config']['label_source']==meta['sha256']
            assert all(torch.equal(x.detach().cpu(),saved['ema']['gripper.'+k]) for k,x in post.gripper.state_dict().items())
            torch.nn.ModuleDict({'field':post.field,'gripper':post.gripper}).load_state_dict(saved['ema'],strict=True)
        assert all(torch.equal(v,live.model.state_dict()[k]) for k,v in front.state_dict().items())
        assert all(torch.equal(v,live.post.model.state_dict()[k]) for k,v in post.state_dict().items())
        ref_lanes=predict_lanes(refs,post,'staged',field=True)
        count=np.zeros(4,dtype=int)
        elapsed={'J35':[],'post':[]}
        def compare(xyz,rot,cls):
            got,orient=fk(live.chunk[:,:6])
            assert np.array_equal(live.chunk[:,6],expected[cls])
            assert [INTENTS[j] for j in cls]==live.intents
            count[:]+=np.bincount(cls,minlength=4)
            err=np.array([np.linalg.norm(xyz-got,axis=-1).max(),
                          tr.geom.rotation_deg(rot,orient).max()])
            assert np.max(err)<.001,err
            return err
        windows=[]
        for episode in cache.episodes("test"):
            ep=episode['ep']
            path=station.parent/'recordings'/ep['episode_id']/'alignment.jsonl'
            raw=[json.loads(r) for r in path.read_bytes().splitlines() if r.strip()]
            live.reset_history()
            past=[]
            in_post=False
            top=np.zeros(2)
            n_pre=n_post=0
            for i in episode['bases']:
                h=cache.history(episode,i)
                pos=ep['source_rows_inclusive'][0]+int(i)-ep['start']
                w=raw[pos-7:pos+1]
                times=[r["sample_monotonic_ns"] for r in w]
                seq=[tuple(r["cameras"][c]["sequence"] for c in ("overhead","wrist")) for r in w]
                qh=ds.history_q[i]
                query=dict(mode_at_query="preview",execution=0,q=qh[-1].tolist(),
                           state_rows=qh.tolist(),previous_sent=None,previous_stamp=None)
                if not n_pre:assert not outside_start(query['q'],p)
                a=time.monotonic()
                target=live.predict_window(h.transpose(0,1,3,4,2),query,times,seq)
                dt=(time.monotonic()-a)*1e3
                z=live.trace
                if z["recomputed"]:
                    if z["solve_reason"]!="horizon":past=[]
                    in_post=any(past)
                    elapsed[z['policy_stage']].append(dt)
                    x=ds.inputs[i].copy()
                    if in_post:x[:4]=memory(past)
                    np.testing.assert_allclose(z['prior_close_features'],x[:4],atol=1.e-6)
                    xyz,rot,cls=predict(post if in_post else front,h[None].copy(),qh[-1:,:],x[None])
                    top=np.maximum(top,compare(xyz[0],rot[0],cls[0]))
                    if in_post:n_post+=1
                    else:n_pre+=1
                assert z["prior_steps"]==min(48,len(past))
                assert z["policy_stage"]==("post" if in_post else "J35")
                assert np.array_equal(target,live.chunk[z['offset']])
                past.append(target[6]==15)
            windows.append(dict(rank=ep['reverse_rank'],windows=len(episode['bases']),front=n_pre,post=n_post,
                                max_position_mm=float(top[0]),max_rotation_deg=float(top[1])))
        assert len(windows)==8 and sum(row['windows'] for row in windows)==1478
        assert all(z['front'] and z['post'] for z in windows)
        print(variant,"test ok",flush=True)
        field=[]
        for j,(arc,lane) in enumerate(zip(refs,ref_lanes)):
            filename,=(station.parent/'policy_runs').glob(f'20261213_{NAMES[j]}_B3-Drawer-*-20261213.jsonl')
            rows=[json.loads(q) for q in (filename.with_suffix('')/'inputs.jsonl').read_bytes().splitlines()
                  if q.strip()]
            data={r['stamp']:r for r in rows if r['mode_at_query']=='execute'}
            sent=[r for r in map(json.loads,filename.read_bytes().splitlines()) if r.get('sent') and r.get('mode')=='execute']
            assert len(sent)==arc['n']
            blocks=lane['blocks']
            live.reset_history()
            prev=arc['q'][0].tolist()
            ack=None
            top=np.zeros(2)
            flags=[]
            starts=[]
            for i,r in enumerate(sent):
                record=data[r['stamp']]
                w=record['window']
                if i%8==0:h=arc['images'](i)
                else:
                    image=cv2.imread(str(filename.with_suffix('')/w[-1]['images']['model']))
                    pair=np.stack(np.split(image[:,:,::-1],2,axis=1)).transpose(0,3,1,2)
                    h=np.concatenate([h[1:],pair[None]])
                times=[row['stamp'] for row in w]
                seq=[tuple(row['cameras'][cam]['sequence'] for cam in ('external','wrist')) for row in w]
                query=dict(mode_at_query='execute',execution=1,q=r['q'],previous_sent=prev,previous_stamp=ack,
                           state_rows=record['plan']['state_rows'])
                target=live.predict_window(h.transpose(0,1,3,4,2),query,times,seq)
                k,rel,y,late=blocks[i//8]
                z=live.trace
                assert z['offset']==i%8 and z['recomputed']==(i%8==0)
                assert z['policy_stage']==('post' if late else 'J35')
                assert z['prior_steps']==min(i,48)
                if i%8==0:
                    assert k==i
                    if late:starts.append(i)
                    np.testing.assert_allclose(z['prior_close_features'],memory(flags) if late else np.zeros(4),atol=1e-6)
                    xyz,rot=tr.geom.compose(np.array(r['q'][:6]),rel)
                    top=np.maximum(top,compare(xyz,rot,y))
                assert z['jaw_intent']==INTENTS[y[i%8]] and target[6]==expected[y[i%8]]
                flags.append(target[6]==15)
                prev,ack=target,times[-1]
            first=flags.index(True) if any(flags) else None
            transfer=starts[0] if starts else None
            again=sum(a and not b for a,b in zip(flags,flags[1:]))
            assert (first,again,len(starts))==tuple(gold[variant][j][n] for n in ('first','reopen','post_blocks'))
            if j==0:
                assert first==93 and transfer==96 and flags==[False]*93+[True]*92
                # Rehearse preview -> new run while the old post stage was active.
                query.update(mode_at_query='preview',execution=0,previous_sent=None,previous_stamp=None)
                times=[n+33_333_333 for n in times]
                seq=[(u+1,v+1) for u,v in seq]
                live.predict_window(h.transpose(0,1,3,4,2),query,times,seq)
                assert live.trace['policy_stage']=='J35' and live.trace['prior_steps']==0
                # Start from a real preview of the 185-step stream and test execution reset below.
            else:assert not starts
            field.append(dict(clock=arc['clock'],steps=len(flags),blocks=len(blocks),post=len(starts),first=first,
                transfer=transfer,reopens=again,max_position_mm=float(top[0]),max_rotation_deg=float(top[1])))
        # Test explicit reset, session change, skip within the overlap and non-overlap.
        h=refs[0]['images'](160)
        q=refs[0]['q'][20].tolist()
        live.reset_history()
        def tick(i,ex,prev=None,stamp=None,reset=False):
            times=[(1000+i+a)*33_333_333 for a in range(8)]
            seq=[(800+i+a,500+i+a) for a in range(8)]
            x=dict(mode_at_query='execute' if ex else 'preview',execution=ex,q=q,previous_sent=prev,
                   previous_stamp=stamp,state_rows=[q]*8,reset_history=reset)
            return live.predict_window(h.transpose(0,1,3,4,2),x,times,seq),times[-1]
        for i in range(9):tick(i,0)
        assert live.trace['policy_stage']=='post'
        x,a=tick(9,2,q)
        assert live.trace['policy_stage']=='J35' and live.trace['prior_steps']==0
        x,a=tick(11,2,x,a)
        assert live.trace['offset']==2 and live.trace['prior_steps']==1
        x,a=tick(20,2,x,a)
        assert live.trace['policy_stage']=='J35' and live.trace['prior_steps']==0
        tick(21,0,reset=True)
        assert live.trace['policy_stage']=='J35' and live.trace['prior_steps']==0
        report=dict(profile=key,sha256=p['sha256'],native_can_offline_verified=True,windows=windows,field=field,
            classes=count.tolist(),class_mismatches=0,width_mismatches=0,stage_mismatches=0,
            old_models_checked=True,reset_tests=True,front_sha256=meta['front_sha256'],post_base_sha256=meta['post_base_sha256'],
            branch_state_dicts_equal=True,gripper_transport='Pika USB 0x17',intent_target_mm=expected.tolist(),
            median_replan_ms={k:round(float(np.median(v)),3) for k,v in elapsed.items()},
            predictor_sha256=digest(station/'b3_state5_policy.py'),runner_sha256=digest(station/'runner.py'))
        (work/f'verified-{key}.json').write_text(json.dumps(report,indent=2)+'\n')
        print(variant,"replay ok",field[0],count.tolist(),flush=True)
        del live,post

if __name__=='__main__':
    inspect(*map(Path,sys.argv[1:3]))
