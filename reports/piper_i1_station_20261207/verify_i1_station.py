"""Read-only acceptance replay for the staged PiPER I1 console."""

import argparse
from hashlib import sha256
from inspect import unwrap
import json
import math
import os
from pathlib import Path
import sys


GROUPS = ("clean", "noise", "zero")
HISTORY = HORIZON = 8
MODE = "i1_native_can"
ARM_ATOL = 1e-6
JAW_ATOL = 1e-4


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_guard(read_only_roots):
    """Block Python hardware access, subprocesses, and writes into the training inputs."""
    failures = []

    def guard(event, args):
        deny = (event.startswith("socket.") or event in {
            "subprocess.Popen", "os.system", "os.fork", "os.forkpty", "os.exec", "os.posix_spawn", "pty.spawn",
        })
        if event == "open" and not isinstance(args[0], int):
            name = os.fsdecode(args[0])
            path = Path(name).resolve()
            device_roots = ("/dev", "/proc/net", "/sys/class/net", "/sys/bus/usb")
            deny = any(name == root or name.startswith(root + "/") or str(path).startswith(root + "/")
                       or str(path) == root for root in device_roots)
            # PyTorch imports open standard process devices, and CUDA needs its own device nodes.
            if str(path) in ("/dev/null", "/dev/urandom", "/dev/random") or str(path).startswith("/dev/nvidia"):
                deny = False
            write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
            if args[2] & write_flags:
                deny |= any(path.is_relative_to(root) for root in read_only_roots)
        if deny:
            failures.append(event)
            raise PermissionError(f"Offline I1 acceptance blocked {event}")

    sys.dont_write_bytecode = True
    sys.addaudithook(guard)
    probes = (("socket.__new__", None, 29, 3, 1), ("open", "/dev/video0", "rb", os.O_RDONLY))
    for event, *args in probes:
        try:
            sys.audit(event, *args)
        except PermissionError:
            continue
        raise RuntimeError(f"Offline audit failed to block {event}")
    require(len(failures) == len(probes), "Python audit hook did not register")
    failures.clear()
    return failures


def digest(path):
    with path.open("rb") as stream:
        value = sha256()
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def same_module(module, directory, file):
    require(Path(module.__file__).resolve() == (directory/file).resolve(), f"Unexpected module loaded for {file}")


def load_cases(dataset, run, data, adapter, cv2, np, count):
    cache = run/"cache"
    meta = read_json(cache/"metadata.json")
    native = json.loads(data.checked_bytes(dataset/"manifest.json", meta["dataset_manifest_sha256"]))
    source_masks = json.loads(data.checked_bytes(dataset/"sampling_manifest.json", meta["sampling_manifest_sha256"]))
    source = {record["episode_id"]: record for record in native["episodes"]}
    masks = {record["episode_id"]: record for record in source_masks["episodes"]}
    samples = [ep for ep in meta["episodes"] if ep["split"] == "test"]
    require(len(samples) == 8 and meta["camera_order"] == ["overhead", "wrist"], "Unexpected held-out cache or camera order")
    require([sum(ep["split"] == split for ep in meta["episodes"]) for split in ("train", "val", "test")] == [61, 8, 8],
            "Unexpected frozen split")
    arrays = {name: np.load(cache/f"{name}.npy", mmap_mode="r", allow_pickle=False) for name in
              ("images", "state", "command", "stamps_ns", "gap_after", "test")}
    require(sha256(arrays["test"].astype("<i8", copy=False).tobytes()).hexdigest() == meta["index_sha256"]["test"],
            "Held-out window index hash changed")
    cases = []
    sample_indices = np.linspace(0, len(samples)-1, count, dtype=int)
    for index in sample_indices:
        ep = samples[index]
        name, start, stop = ep["episode_id"], ep["start"], ep["stop"]
        raw = data.read_episode(dataset, source[name], masks[name], "test", start)
        sl = slice(start, stop)
        for key, expected in (("state", raw.state), ("command", raw.command), ("stamps_ns", raw.stamps), ("gap_after", raw.gap_after)):
            require(np.array_equal(arrays[key][sl], expected), f"Archive/cache {key} disagreement for {name}")
        indexed = arrays["test"][(arrays["test"] >= start) & (arrays["test"] < stop)]
        require(np.array_equal(indexed, raw.indices), f"Test index disagreement for {name}")
        anchors = [int(t)-start for t in indexed if t-start >= HISTORY-1 and t+HORIZON < stop
                   and not arrays["gap_after"][t-HISTORY+1:t+HORIZON].any()]
        require(anchors, f"No clean history, chunk and next anchor in {name}")
        first = anchors[len(anchors)//2] - HISTORY + 1
        pixels = []
        for row in range(first, first+HISTORY+HORIZON):
            views = [cv2.imdecode(np.frombuffer(track[row].read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
                     for track in raw.camera_files]
            require(all(view is not None for view in views), f"Could not decode original BGR views in {name}")
            prepared = adapter.prepare_views(views)
            require(np.array_equal(prepared.transpose(0, 3, 1, 2), arrays["images"][start+row]),
                    f"RGB cache mismatch in {name} at row {row}")
            pixels.append(prepared)
        case_rows = slice(first, first+len(pixels))
        rows = (dataset/source[name]["episode_dir"]/"alignment.jsonl").read_bytes().splitlines()[case_rows]
        camera_rows = [json.loads(line)["cameras"] for line in rows]
        sequences = [tuple(row[role]["sequence"] for role in meta["camera_order"]) for row in camera_rows]
        window = dict(episode_id=name, anchor_row=anchors[len(anchors)//2], row_indexing="zero_based",
                      history_frames=HISTORY, rollout_steps=HORIZON)
        cases.append(dict(pixels=pixels, state=raw.state[case_rows], command=raw.command[case_rows],
                          stamps=raw.stamps[case_rows], sequences=sequences, window=window,
                          history_cache=arrays["images"][start+first:start+first+len(pixels)]))
    return meta, cases


def validate_simulation(native_can, np):
    q = [0., 1., -0.8, 0., 0., 0., 90.]
    state = native_can.I1CanState(0)
    state.joints.extend([(10_000_000, 8_000_000, q[:6]), (30_000_000, 29_000_000, [x+0.1 for x in q[:6]])])
    state.widths.extend([(11_000_000, q[6], 0x40, None), (31_000_000, 80., 0x40, None)])
    measured, stamps = state.observation_sample(20_000_000)
    require(measured == q and stamps["gripper_ns"] == 11_000_000 and stamps["joint_last_ns"] == 10_000_000,
            "Native state must select feedback at or before the camera stamp")
    require(state.observation(100_000_000) is None, "Native state should reject stale feedback")
    requested = [0.5, *q[1:6], 103.]
    limited = native_can.bounded_i1_target(requested, measured, q, 0.03)
    require(0 < limited[0] < requested[0] and 90 < limited[6] < 100 and np.isfinite(limited).all(),
            "Native filter did not bound joint and gripper step")
    guard_rejected = False
    try:
        native_can.bounded_i1_target(requested, [*q[:6], 101.], q, 0.03)
    except ValueError:
        guard_rejected = True
    require(guard_rejected, "Native filter should reject out-of-range measured gripper width")


def query(case, row, previous=None, old_stamp=None):
    active = row >= HISTORY-1
    return dict(q=case["state"][row], mode_at_query="execute" if active else "preview", execution=int(active),
                camera_sequences=case["sequences"][row], previous_sent=previous, previous_stamp=old_stamp)


def archive_rollout(train, model, case, row, previous, np):
    frames = np.array(case["history_cache"][None, row-HISTORY+1:row+1])
    return train.predict_raw(model, frames, case["state"][None, row], np.asarray(previous)[None])[0]


def verify_replay(model, reference, train, cases, np):
    worst = np.zeros(2)
    replan_worst = np.zeros(2)
    anchor = HISTORY-1

    def compare(actual, expected, extrema):
        require(np.asarray(actual).shape == (7,) and np.isfinite(actual).all(), "Invalid seven-axis station output")
        diff = np.abs(np.asarray(actual)-expected)
        errors = (float(np.max(diff[:6])), float(diff[6]))
        np.maximum(extrema, errors, out=extrema)
        require(errors[0] <= ARM_ATOL and errors[1] <= JAW_ATOL, f"Station/train rollout mismatch rad, mm: {errors}")

    def from_archive(case, force_filter):
        model.reset_history()
        sent = case["command"][anchor-1].copy()
        prior_stamp = int(case["stamps"][anchor-1])
        for row, pixels in enumerate(case["pixels"]):
            stamp = int(case["stamps"][row])
            result = model.predict_recorded(pixels, query(case, row, sent, prior_stamp), stamp)
            if row < anchor:
                require(not model.trace["ready"] and np.array_equal(result, case["state"][row]), "Warmup emitted a learned command before eight frames")
                continue
            offset = (row-anchor) % HORIZON
            if force_filter and row == anchor+1:
                offset = 0
            if offset == 0:
                expected = archive_rollout(train, reference, case, row, sent, np)
                plan_stamp = stamp
                require(np.array_equal(np.asarray(model.trace["anchor"], dtype=np.float32), sent), "Console did not bind the latest acknowledged anchor")
            require(model.trace["ready"] and model.trace["offset"] == offset and model.trace["chunk_stamp"] == plan_stamp,
                    "History or chunk changed before the required replan")
            compare(result, expected[offset], replan_worst if force_filter else worst)
            if force_filter and row == anchor+1:
                bad = query(case, row+1, sent, stamp-1)
                try:
                    model.predict_recorded(case["pixels"][row+1], bad, int(case["stamps"][row+1]))
                except ValueError:
                    require(not model.history, "Missing acknowledgement must reset station history")
                    return
                raise ValueError("Station accepted a stale dispatch acknowledgement")
            # Emulate SDK command resolution. No hardware calls or measured feedback overrides.
            sent = np.array(result, dtype=np.float32)
            sent[:6] = np.deg2rad(np.round(np.rad2deg(sent[:6])*1000)/1000)
            sent[6] = round(float(sent[6])*1000)/1000
            prior_stamp = stamp
            if force_filter and row == anchor:
                sent[0] += math.radians(0.2)

    for case in cases:
        from_archive(case, False)
        from_archive(case, True)
    return dict(full_chunks=len(cases), full_chunk_steps=HORIZON*len(cases), next_chunk_anchors=len(cases),
                filtered_ack_replans=len(cases), stale_ack_rejections=len(cases),
                max_abs_output_error_joint_rad=float(worst[0]), max_abs_output_error_gripper_mm=float(worst[1]),
                max_abs_filtered_replan_error_joint_rad=float(replan_worst[0]),
                max_abs_filtered_replan_error_gripper_mm=float(replan_worst[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True, help="Staged console module directory")
    parser.add_argument("--run", type=Path, required=True, help="Formal I1 ODE run with code, cache and final EMA files")
    parser.add_argument("--dataset", type=Path, required=True, help="Frozen I1 v2 export and original camera JPEGs")
    parser.add_argument("--out", type=Path, required=True, help="New directory for the three lightweight receipts")
    parser.add_argument("--episodes", type=int, choices=range(3, 9), default=3)
    args = parser.parse_args()
    stage, run, dataset = (path.resolve(strict=True) for path in (args.stage, args.run, args.dataset))
    out = args.out.resolve()
    require(not out.exists() and out.parent.is_dir(), "Evidence requires a new directory with an existing parent")
    blocked = audit_guard((run, dataset))
    sys.path[:0] = [str(run/"code"), str(stage)]
    import cv2
    import numpy as np
    import torch
    import data
    import train
    import i1_native_can
    import i1_policy
    import runner

    for module, root in ((i1_policy, stage), (i1_native_can, stage), (runner, stage), (data, run/"code"), (train, run/"code")):
        same_module(module, root, module.__name__+".py")
    require(Path(unwrap(train.predict_raw).__code__.co_filename).resolve() == (run/"code/model.py").resolve(),
            "Reference rollout did not resolve to the formal I1 model")
    require((Path(i1_policy.WORK).parent/"offline_diagnostics/i1_ode_state_20261207").resolve() == run,
            "Candidate catalog location must resolve to the supplied training run")
    profiles = read_json(stage/"profiles.json")
    require(profiles == runner.PROFILES, "Candidate runner used a different profile catalog")
    require(torch.cuda.is_available(), "A CUDA device is required to verify the actual console loading path")
    cv2.setNumThreads(1)
    validate_simulation(i1_native_can, np)
    metadata, cases = load_cases(dataset, run, data, i1_policy.I1Predictor, cv2, np, args.episodes)
    official = read_json(run/"offline_evaluation.json")
    files = {name: digest(stage/name) for name in ("runner.py", "bus.py", "i1_policy.py", "i1_native_can.py", "desktop.py", "profiles.json")}
    results = {}
    for group in GROUPS:
        key = f"I1-ode50-{group}-20261207"
        profile = profiles[key]
        checkpoint = run/group/"ema_050.pt"
        training = read_json(run/group/"status.json")
        require(profile["execution_mode"] == MODE and profile["group"] == group and profile["task"] == "I1",
                f"Wrong console route for {key}")
        require(training["stage"] == "complete" and training["epochs"] == 50 and training["steps"] == 16050
                and profile["sha256"] == training["final_ema_sha256"] == official["groups"][group]["checkpoint_sha256"],
                f"Console profile differs from the formal 50-epoch evaluation for {key}")
        reference = train.load_model(checkpoint, metadata, "cuda")
        routes = {}
        for entry, load in (("direct", i1_policy.I1Predictor), ("runner", runner.load_policy)):
            model = load(profile)
            require(type(model) is i1_policy.I1Predictor and next(model.model.parameters()).device.type == "cuda",
                    f"{entry} did not load a CUDA I1 predictor")
            routes[entry] = verify_replay(model, reference, train, cases, np)
            del model
        del reference
        require(not blocked, "Candidate attempted prohibited device, socket, process or file access")
        results[key] = dict(verified=True, profile=key, profile_key=key, group=group, execution_mode=MODE, epoch=50,
                            optimizer_steps=16050, sha256=profile["sha256"], checkpoint_sha256=profile["sha256"],
                            model_sha256=profile["model_sha256"], windows=[c["window"] for c in cases],
                            metadata_sha256=profile["metadata_sha256"], profiles_sha256=files["profiles.json"], files_sha256=files,
                            dataset_manifest_sha256=metadata["dataset_manifest_sha256"],
                            sampling_manifest_sha256=metadata["sampling_manifest_sha256"],
                            checks=dict(test_episodes=len(cases), pixel_exact_camera_pairs=sum(len(c["pixels"]) for c in cases),
                                        native_feedback_and_limits_simulated=True, python_device_socket_and_process_guard=True,
                                        blocked_attempts=0, cuda=True, tolerances=dict(joint_rad=ARM_ATOL, gripper_mm=JAW_ATOL),
                                        routes=routes))
        print(f"Accepted CUDA replay for {key}", file=sys.stderr, flush=True)
    out.mkdir(mode=0o700)
    for key, result in results.items():
        with (out/f"verified-{key}.json").open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps({"verified": True, "profiles": list(results), "test_episodes": len(cases)}, allow_nan=False))


if __name__ == "__main__":
    main()
