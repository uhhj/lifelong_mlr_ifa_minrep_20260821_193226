"""Recompute the held-out and failure-archive predictions. Only file I/O, no robot device."""
from pathlib import Path
import sys
import json
import numpy as np
import torch
import cv2


def inspect(station, dest):
    sys.path.insert(0, str(station))
    import runner
    from catalog import outside_start, digest
    from i1_eef_ik import fk
    from pika_usb17 import POSITION
    root = station.parent.parent / "offline_diagnostics/b3_drawer_state5_20261213"
    sys.path.insert(0, str(root / "code"))
    import train5 as tr
    from score5 import predict, common
    run = root.parent / "b3_drawer_j_p0_20261213"
    sys.path.insert(0, str(run))
    from train_p0 import memory
    from field_p0 import archive
    from b3_state5_policy import INTENTS
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cache = common.Cache(tr.OLD / "cache")
    reports = {}
    expected = np.array([70.,30.,30.,70.])
    for key,p in runner.PROFILES.items():
        if not p.get("prior_close_occupancy"):
            continue
        g = p["group"]
        live = runner.load_policy(p)
        assert live.graph is not None
        assert runner.uses_i1_pika_usb17(p) and not runner.uses_fixed_grip(key,p)
        assert np.array_equal(live.targets, expected)
        for width in (0., 15., 30., 50., 70.):
            assert [runner.pika_binary_goal(p,x,width) for x in [30,49.99,50,70]] == [30,30,70,70]
        assert all(POSITION[x][0]==0x17 for x in [30,70])
        ds = tr.Dataset(g)
        ck = station.parent / p["checkpoint"]
        pre = tr.read(run / "preflight.json")
        train = tr.load_ema(ds, ck, pre)
        assert ds.motion == pre["protocol"]["observation_contract"]
        all_classes = np.zeros(4, np.int64)

        def compare(h, q, x):
            xyz, r, cls = predict(train, h[None].copy(), q[None], x[None].copy())
            got, orient = fk(live.chunk[:, :6])
            assert np.array_equal(live.chunk[:, 6], expected[cls[0]])
            assert [INTENTS[j] for j in cls[0]] == live.intents
            all_classes[:] += np.bincount(cls[0], minlength=4)
            err = np.array([np.linalg.norm(xyz[0]-got,axis=-1).max(),
                            tr.geom.rotation_deg(r[0],orient).max()])
            assert np.max(err) < .001, err
            return err

        scores = []
        for episode in cache.episodes("test"):
            ep = episode["ep"]
            path = station.parent / "recordings" / ep["episode_id"] / "alignment.jsonl"
            raw = [json.loads(s) for s in path.read_bytes().splitlines() if s.strip()]
            live.reset_history()
            past = []
            blocks = 0
            top = np.zeros(2)
            for idx in episode["bases"]:
                h = cache.history(episode,idx)
                pos = ep["source_rows_inclusive"][0] + int(idx)-ep["start"]
                times = [r["sample_monotonic_ns"] for r in raw[pos-7:pos+1]]
                seq = [tuple(r["cameras"][c]["sequence"] for c in ("overhead","wrist"))
                       for r in raw[pos-7:pos+1]]
                qh = ds.history_q[idx]
                if blocks==0:
                    assert not outside_start(qh[-1].tolist(),p)
                query = dict(mode_at_query="preview",execution=0,q=qh[-1].tolist(),
                             state_rows=qh.tolist(), previous_sent=None, previous_stamp=None)
                got = live.predict_window(h.transpose(0,1,3,4,2),query,times,seq)
                if live.trace["recomputed"]:
                    if live.trace["solve_reason"] != "horizon":
                        past = []
                    x = ds.inputs[idx].copy()
                    x[:4] = memory(past)
                    np.testing.assert_allclose(live.trace["prior_close_features"], x[:4], atol=1e-6)
                    top = np.maximum(top,compare(h,qh[-1],x))
                    blocks += 1
                assert np.array_equal(got,live.chunk[live.trace["offset"]])
                past.append(got[-1] == 30)
            scores.append(dict(rank=ep["reverse_rank"],windows=len(episode["bases"]),action_blocks=blocks,
                               max_position_mm=float(top[0]),max_rotation_deg=float(top[1])))
        # No actuation object is constructed. Simulate the scheduler's replies
        # to the model in memory, never sending any command to a device.
        arc = archive(ds)
        gold = tr.read(run/'evaluation/field.json')
        assert gold['record'] == arc['signature'] and gold['results']['selected']['weight']==digest(ck)
        primary = gold['results']['selected']['primary']
        labels = ''.join(t['plan'][:t['used']] for t in primary['blocks'])
        def frame(i, session=0, previous=None, stamp=None, reset=False):
            s = 10**12+i*33_333_333
            times = [int(s-(7-a)*33_333_333) for a in range(8)]
            seq = [(500+i+a,1000+i+a) for a in range(8)]
            query = dict(q=arc['q'][i].tolist(),state_rows=arc['plans'][i]['state_rows'],
                         mode_at_query="execute" if session else "preview",execution=session,
                         previous_sent=previous,previous_stamp=stamp,reset_history=reset)
            return live.predict_window(arc['rgb'][i].transpose(0,1,3,4,2),query,times,seq),s

        # A warmed preview with close decisions must not enter a fresh run.
        live.reset_history()
        for i in range(152,168):
            frame(i)
        assert any(live.close_history)
        first, stamp = frame(168,1,arc['q'][168].tolist())
        assert live.trace['prior_steps']==0 and not any(live.trace['prior_close_features'])
        assert live.trace['solve_reason']=='session_changed'
        # A skipped prediction consumes only the selected jaw decision.
        got, stamp = frame(170,1,first,stamp)
        assert live.trace['offset']==2 and live.trace['prior_steps']==1
        frame(181,1,got,stamp)
        assert live.trace['solve_reason']=='window_changed' and live.trace['prior_steps']==0
        frame(182,reset=True)
        assert live.trace['prior_steps']==0

        live.reset_history()
        prev, stamp = arc['q'][0].tolist(), None
        past = []
        blocks = 0
        top = np.zeros(2)
        for i in range(185):
            got,stamp = frame(i,2,prev,stamp)
            assert live.trace['offset']==i%8 and live.trace['recomputed']==(i%8==0)
            assert live.trace['prior_steps']==min(i,48)
            if i%8==0:
                x = arc['obs'][i].copy()
                x[:4] = memory(past)
                np.testing.assert_allclose(live.trace['prior_close_features'],x[:4],atol=1e-6)
                top = np.maximum(top,compare(arc['rgb'][i],arc['q'][i],x))
                assert ''.join(v[0] for v in live.intents)==primary['blocks'][blocks]['plan']
                blocks += 1
            assert np.array_equal(got,live.chunk[i%8])
            assert live.trace['jaw_intent'][0]==labels[i]
            assert got[-1] == (30. if labels[i] in 'CH' else 70.)
            past.append(got[-1]==30)
            prev=got
        assert blocks == 24 and past==([False]*92+[True]*93)
        field = [dict(blocks=blocks, steps=len(past),reopens=0,closed_tail=sum(past),
                      first_close_index=past.index(True),history_checks=blocks,
                      max_position_mm=float(top[0]),max_rotation_deg=float(top[1]))]
        assert len(scores)==8 and min(all_classes)>0
        report = dict(profile=key,sha256=digest(ck),native_can_offline_verified=True,windows=scores,
                      field=field,session_reset=True,skipped_step=True,gap_reset=True,
                      history_order_verified=True,classes=all_classes.tolist(),class_mismatches=0,width_mismatches=0,
                      predictor_sha256=digest(station/"b3_state5_policy.py"),runner_sha256=digest(station/"runner.py"),
                      arm_transport="CAN",gripper_transport="Pika USB 0x17",intent_target_mm=expected.tolist())
        (dest/f"verified-{key}.json").write_text(json.dumps(report,indent=2)+"\n")
        reports[g] = dict(windows=sum(x["windows"] for x in scores),
                          blocks=sum(x["action_blocks"] for x in scores),archive_blocks=blocks,
                          classes=all_classes.tolist(),max_mm=max(x["max_position_mm"] for x in scores+field),
                          max_deg=max(x["max_rotation_deg"] for x in scores+field))
        print(g, reports[g], flush=True)
        del train,live,ds
    assert len(reports)==1
    return reports


if __name__ == "__main__":
    result = inspect(*map(Path,sys.argv[1:3]))
    print(json.dumps(result))
