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
    from replay5 import load_archive
    from b3_state5_policy import INTENTS
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    cache = common.Cache(tr.OLD / "cache")
    reports = {}
    expected = np.array([70.,30.,30.,70.])
    archives = [load_archive(stamp) for stamp in ["185124","185250","185443","213027","214114"]]
    for key,p in runner.PROFILES.items():
        if p.get("predictor") != "b3_state5":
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
        pre = tr.read(root / "variants" / g / "preflight.json")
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
                    top = np.maximum(top,compare(h,qh[-1],ds.inputs[idx]))
                    blocks += 1
                assert np.array_equal(got,live.chunk[live.trace["offset"]])
            scores.append(dict(rank=ep["reverse_rank"],windows=len(episode["bases"]),action_blocks=blocks,
                               max_position_mm=float(top[0]),max_rotation_deg=float(top[1])))
        field = []
        for path, _, _, blocks, _, _ in archives:
            source = {r["stamp"]:r for r in map(json.loads,(path.with_suffix("")/"inputs.jsonl").read_bytes().splitlines())}
            records = [r for r in map(json.loads,path.read_bytes().splitlines()) if r.get("sent") and r.get("mode")=="execute"]
            keys = list(dict.fromkeys(source[r["stamp"]]["plan"]["chunk_stamp"] for r in records))
            assert len(keys)==len(blocks)
            top = np.zeros(2)
            unavailable = 0
            for t, (h, qh, gaps) in zip(keys,blocks):
                w = source[t]["window"]
                seq = [tuple(r["cameras"][c]["sequence"] for c in ("external","wrist")) for r in w]
                stamps = [r["stamp"] for r in w]
                # load_archive recovered any older missing feedback by time interpolation.
                live.reset_history()
                query = dict(mode_at_query="preview",execution=0,q=qh[-1].tolist(),
                             state_rows=qh.tolist(), previous_stamp=None,previous_sent=None)
                live.predict_window(h.transpose(0,1,3,4,2),query,stamps,seq)
                x = tr.normalize(qh[None],tr.MODES[g],ds.metadata["state_center"],ds.metadata["state_scale"],
                                 ds.motion["delta_scale"],tr.geom)[0]
                top = np.maximum(top,compare(h,qh[-1],x))
                unavailable += int(any(gaps))
            field.append(dict(stamp=path.name.split("_")[1],blocks=len(blocks),interpolated=unavailable,
                              max_position_mm=float(top[0]),max_rotation_deg=float(top[1])))
        assert len(scores)==8 and sum(z["blocks"] for z in field)==100 and min(all_classes)>0
        report = dict(profile=key,sha256=digest(ck),native_can_offline_verified=True,windows=scores,
                      field=field,classes=all_classes.tolist(),class_mismatches=0,width_mismatches=0,
                      predictor_sha256=digest(station/"b3_state5_policy.py"),runner_sha256=digest(station/"runner.py"),
                      arm_transport="CAN",gripper_transport="Pika USB 0x17",intent_target_mm=expected.tolist())
        (dest/f"verified-{key}.json").write_text(json.dumps(report,indent=2)+"\n")
        reports[g] = dict(windows=sum(x["windows"] for x in scores),
                          blocks=sum(x["action_blocks"] for x in scores),failed_blocks=100,
                          classes=all_classes.tolist(),max_mm=max(x["max_position_mm"] for x in scores+field),
                          max_deg=max(x["max_rotation_deg"] for x in scores+field))
        print(g, reports[g], flush=True)
        del train,live,ds
    assert len(reports)==3
    return reports


if __name__ == "__main__":
    result = inspect(*map(Path,sys.argv[1:3]))
    print(json.dumps(result))
