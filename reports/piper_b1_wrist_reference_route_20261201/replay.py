"""Verify reference selection on archived frames and bounded motion with lagged feedback."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

from build import REPORTS, build, load, read


def check(root, stage):
    built = build(root, stage)
    sys.path[:0] = [str(stage), str(root/"gate1127/original"), str(root/"b1_height_preview_1201/payload")]
    from b1_coupled_approach import plan, tcp
    from b1_wrist_reference import VIEW_SPEED_MM_S, WristReference, visible_wood
    from bus import bounded_target

    fk_file = root/"repeat_alignment_review/fit_gripper.py"
    archives = read(root/"b1_wrist_handover_field_private.json")
    native = read(root/"b1_wrist_reference_native_private.json")
    previous = read(REPORTS/"piper_b1_wrist_handover_20261201/evidence.json")["field"]
    flange = load(fk_file,"replay_verified_fk").flange
    config = read(stage/"b1_wrist_reference.json")
    verify = {}
    for name, archive in archives.items():
        assert archive["main_sha256"] == native[name]["hash"] == previous[name]["source_hash"]
        assert hashlib.sha256(fk_file.read_bytes()).hexdigest() == archive["kin_sha256"]
        frames = archive["frames"]
        anchor = frames[0]["q"]
        transform = flange(np.degrees(anchor[:6]))
        tool = transform[:3,:3].T@(frames[0]["xyz"]-transform[:3,3])
        controller = WristReference(config)
        selection = None
        for row, (stamp, wood) in zip(frames,native[name]["observations"],strict=True):
            assert stamp == row["stamp"]
            q = row["q"]
            block = np.asarray(row["block"]) if row["block"] is not None else None
            permitted = wood is not None and 12 <= row["distance"] <= 48 and row["xyz"][2] > controller.floor+10
            target, _ = controller.observe(stamp, block, permitted, q, anchor, flange, tool, row["wrist_ok"])
            if target is not None:
                selection = row
                break
            anchor = row["sent"]
        assert selection and selection["t"] < 2.1
        end_pose = tcp(target,flange,tool)[0]
        scenario = {}
        for gain in (1.0, .65, .45):
            accepted = np.asarray(anchor)
            measured = np.asarray(selection["q"])
            guard_changes = 0
            motion_steps = Counter()
            min_z = float("inf")
            for tick in range(210):
                command, phase = controller.step(measured,accepted,1/30,flange,tool)
                allowed = np.r_[bounded_target(command,measured,accepted,1/30,b3_tracking=True,arm_only=True),measured[6]]
                guard_changes += not np.allclose(allowed[:6],command[:6],atol=1e-8,rtol=0)
                pos = tcp(allowed,flange,tool)[0]
                min_z = min(min_z,float(pos[2]))
                assert np.linalg.norm(pos-tcp(accepted,flange,tool)[0]) <= VIEW_SPEED_MM_S/30+1e-7
                measured = measured + gain*.34*(allowed-measured)
                accepted = allowed
                motion_steps[phase] += 1
                error = np.linalg.norm(end_pose-tcp(measured,flange,tool)[0])
                if error <= 2 and np.max(abs(measured[:6]-target[:6])) <= np.deg2rad(1):
                    break
            elapsed = selection["t"]+(tick+1)/30
            assert elapsed < 6.3 and min_z >= controller.floor-1e-6 and not guard_changes
            scenario[str(gain)] = dict(arrival_s=float(elapsed), residual_mm=float(error),
                minimum_target_z_mm=min_z, stages=motion_steps)
        goal, reason = controller.observe(selection["stamp"]+30_000_000, controller.block+[24,0], False,
                                          q,anchor,flange,tool,False)
        assert goal is not None and reason == "hold_reference_conflict"
        goal, reason = controller.observe(selection["stamp"]+63_000_000, controller.block, False,
                                          q,anchor,flange,tool,True)
        assert goal is None and reason == "use_wrist" and controller.completed
        verify[name] = dict(current_archived_selection_s=selection["t"], archived_pixel_votes=sum(x[1] is not None for x in native[name]["observations"]),
                            target_z_mm=float(end_pose[2]), simulated_arrival=scenario,
                            moved_block_holds=True, original_wrist_takes_over=True)

    # Independent expert captures and hand-labelled native overhead centers.
    refs = root/"gate1127/wrist_update"
    labels = read(refs/"refs.json")
    marked = {r["episode"]:np.asarray(r["uv"]) for r in read(root/"b1_vision_contrasts/points.json") if r["uv"]}
    with np.load(refs/"private_refs.npz") as arrays:
        images = arrays["im"]
        samples = []
        for index, item in enumerate(labels):
            if item["train"] or item["episode"] not in marked:
                continue
            estimate = marked[item["episode"]]
            matches = 0
            for image in images[index,:3,0]:
                rect = cv2.resize(image,(640,480),interpolation=cv2.INTER_LINEAR)
                matches += visible_wood(np.ascontiguousarray(rect[:,:,::-1]),estimate) is not None
            samples.append(matches)
    assert len(samples)==30 and sum(x>0 for x in samples)>=20
    # Final close remains unavailable until the frozen wrist plan asserts ready.
    ready = plan(wrist_xy=[2,0],overhead_near=True,height=3,wrist_height=3,height_ready=True)
    gate = load(root/"gate1127/candidate/b1_placement.py", "verified_release_gate").B1Placement()
    stream = [False,False,True,True,False,ready.ready,ready.ready,ready.ready]
    events = [gate.next_goal(9_000_000_000+33_000_000*i,True,[200,0,0],66.0,
                           vision=dict(stamp=9_000_000_000+33_000_000*i,aligned=state)) for i,state in enumerate(stream)]
    assert events == [None]*7+[35.0]
    return built | dict(field=verify, independent_labeled_views=len(samples), independent_detected_episodes=sum(x>0 for x in samples),
                        independent_detected_frames=sum(samples), simulated_qualification_only=True,
                        closure_blocked_until_three_original_frames=True, hardware_started=False)


if __name__ == "__main__":
    print(json.dumps(check(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
