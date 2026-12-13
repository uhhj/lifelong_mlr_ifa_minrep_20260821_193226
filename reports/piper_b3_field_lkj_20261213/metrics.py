from assets import *


def summarize():
    result = []
    for p, e in runs():
        s, t0, wall, t, saved, data, pl, q, m, r, f = events_data(p, e)
        cols = []
        for what, h in zip(["prediction", "dispatch", "measured"], [r, f, m]):
            xyz, rot_m = poses(h)
            cols.append((what, xyz, rot_m))
        c = trained("close")
        xyz, R = poses(m)
        delta = (xyz - np.median(c, 0)) @ P
        sw = [i for i in range(len(s)) if s[i].get("pika_write_sent")]
        assert sw == [0] + [i for i in range(1, len(s)) if f[i, 6] != f[i - 1, 6]]
        status = e[-1]
        profile = e[0]["policy"]
        folder = p.with_suffix("")
        record = dict(
            window=p.name[9:15],
            start=time.strftime("%H:%M:%S", time.localtime(wall)),
            model=profile["group"] + str(profile["epoch"]),
            steps=len(s),
            seconds=round((status["mono_ns"] - t0) * 1e-9, 3),
            reason=status["detail"],
            model_hash=profile["sha256"],
            log_hash=sha(p),
            index_hash=sha(folder / "inputs.jsonl"),
            full_windows=sum(len(data[z["stamp"]]["window"]) == 8 for z in s),
            missing_state_rows=sum(len(v["missing_state_indices"]) for v in pl),
            initial_width=round(m[0, 6], 2),
            last_width=round(m[-1, 6], 2),
            switches=[[i, round(float(t[i]), 4), int(f[i, 6])] for i in sw],
            n_closed=int((f[:, 6] == 30).sum()),
            final_relative_training_close_mm=brief(delta[-1]),
            terminal_history=len(saved[-1]["history"]),
        )
        if len(saved[-1]["history"]) < 8:
            rec = {}
            for v in ["external", "wrist"]:
                last = saved[-1]["cameras"][v]["sequence"]
                seq = [
                    z
                    for z in rows(folder / f"camera_timing_{v}.jsonl")
                    if z["kind"] == "frame" and z["sequence"] in (last - 1, last)
                ]
                assert len(seq) == 2
                rec[v] = dict(
                    counter=[z["device_frame_counter"] for z in seq],
                    v4l2=[z["v4l2_sequence"] for z in seq],
                    interval_ms=round(
                        (seq[1]["host_monotonic_ns"] - seq[0]["host_monotonic_ns"]) / 1e6, 3
                    ),
                )
            record["terminal_intervals"] = rec
        if record["n_closed"]:
            assert len(sw) == 16 and sw[1] == 93 and sw[-1] == 145
            track = []
            for a, b in [(93, 145), (145, len(s) - 1), (93, len(s) - 1), (160, 184)]:
                parts = {}
                for what, pos, axis in cols:
                    parts[what] = dict(
                        delta_mm=brief((pos[b] - pos[a]) @ P),
                        rotation_deg=round(float(rot(axis[b], axis[a])), 2),
                    )
                track.append(dict(first=a, last=b, from_s=round(t[a], 4), to_s=round(t[b], 4), **parts))
            record["stages"] = track
            record["min_distance_to_train_close_mm"] = round(
                float(np.min(np.linalg.norm(c - xyz[93], axis=1))), 2
            )
            record["delta_joints_deg"] = brief(np.rad2deg(m[-1, :6] - m[93, :6]))
            record["mean_final_width"] = round(float(m[152:, 6].mean()), 3)
            record["terminal_intent"] = "".join(x["jaw_intent"][0] for x in pl[145:])
            record["whole_block_plans"] = [
                [int(i), round(t[i], 4), "".join(v[0] for v in g["jaw_plan"])]
                for i, g in enumerate(pl)
                if g["recomputed"] and i >= 88
            ]
            record["chart"] = [
                [
                    round(t[i], 4),
                    int(f[i, 6]),
                    round(m[i, 6], 2),
                    *brief((xyz[i] - xyz[93]) @ P),
                    round(float(rot(R[i], R[93])), 2),
                ]
                for i in range(80, len(s))
            ]
            record["range_over_demo_axes_mm"] = brief(
                np.percentile(
                    dxy @ ((xyz[-1] - xyz[93])[:2]) / np.linalg.norm(dxy, axis=1), [0, 50, 100]
                )
            )
        result.append(record)

    def pct(arr):
        return brief(np.percentile(arr, [10, 50, 90], axis=0))

    c, cr = poses(state[[z["close"] for z in marks]])
    holdpose, hr = poses(state[[z["hold"] for z in marks]])
    y, yr = poses(state[[z["pull10"] for z in marks]])
    demo = dict(
        n=len(marks),
        axis=A.tolist(),
        percentiles=[10, 50, 90],
        before_mm=pct([z["start_mm"] for z in marks]),
        held_mm=pct([z["held_mm"] for z in marks]),
        times_s={
            k: pct([(stamps[z[k]] - stamps[z["close"]]) / 1e9 for z in marks])
            for k in ["hold", "pull10", "pull50", "release"]
        },
        rotation_close_pull10=pct(rot(cr, yr)),
        pull_distance_mm=pct((y - c) @ P),
        rotation_close_hold=pct(rot(cr, hr)),
        held_distance_mm=pct((holdpose - c) @ P),
    )
    assert len(result) == 5 and sum(b["steps"] for b in result) == 517
    return dict(field=result, train=demo)


print(json.dumps(summarize(), ensure_ascii=False))
