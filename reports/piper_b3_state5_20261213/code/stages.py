"""B3 action-phase supervision and five-stage sampling, with no hardware dependencies."""

import numpy as np

INTENTS = ("OPEN", "CLOSE", "HOLD", "RELEASE")
STAGES = ("approach", "align", "grasp", "pull_onset", "finish")
SHARES = np.array([15, 30, 25, 20, 10])
REVIEWED = "20261209_204231_2572636"


def label_episodes(ds, audit, geom):
    """Use visual marks for command onset and measured settling for CLOSE -> HOLD."""
    marks = {e["episode"]: e["visual_phase_rows"] for e in audit}
    jaw = np.full(len(ds.state), -1, np.int64)
    stage = np.full(len(ds.state), -1, np.int64)
    stamps = np.load(ds.root / "stamps_ns.npy", mmap_mode="r")
    rows = []
    for ep in ds.metadata["episodes"]:
        key = ep["episode_id"]
        a, b = ep["start"], ep["stop"]
        offset = a - ep["source_rows_inclusive"][0]
        close, release = [offset + marks[key][k] for k in ("closing", "release")]
        if key == REVIEWED:
            # At source row 20 the operator is opening the jaws before approaching.
            assert close == offset + 20 and ep["split"] == "train"
            close = offset + 113
        assert a + 12 <= close < release - 20 < b - 30 and ds.valid[close] and ds.valid[release]
        width = ds.state[:, 6]
        start_width = np.median(width[close - 12 : close - 4])
        held = np.median(width[(close + release) // 2 : release - 8])
        opened = np.median(width[release + 10 : min(release + 22, b)])
        assert held < start_width and held < opened
        settled = width[close:release] <= held + 0.2 * (start_width - held)
        both = settled[1:] & settled[:-1] & ~ds.gap[close : release - 1]
        hold = close + int(np.flatnonzero(both)[0])
        xyz = geom.fk(ds.state[close : release + 1, :6].astype(float))[0]
        axis = xyz[-1] - xyz[0]
        moved = (xyz - xyz[0]) @ axis / np.linalg.norm(axis)
        pull10, pull50 = [close + int(np.flatnonzero(moved >= mm)[0]) for mm in (10, 50)]
        assert close < hold < pull10 < pull50 < release
        align = max(a + 1, int(np.searchsorted(stamps[a:close], stamps[close] - 1_000_000_000)) + a)
        jaw[a:close] = 0
        jaw[close:hold] = 1
        jaw[hold:release] = 2
        jaw[release:b] = 3
        stage[a:align] = 0
        stage[align:close] = 1
        stage[close:pull10] = 2
        stage[pull10:pull50] = 3
        stage[pull50:b] = 4
        rows.append(
            dict(
                rank=ep["reverse_rank"],
                split=ep["split"],
                start=a,
                stop=b,
                align=align,
                close=close,
                hold=hold,
                pull10=pull10,
                pull50=pull50,
                release=release,
                source_close=close - offset,
                previous_close=marks[key]["closing"],
                start_mm=round(float(start_width), 2),
                held_mm=round(float(held), 2),
                released_mm=round(float(opened), 2),
            )
        )
    assert np.all(jaw >= 0) and np.all(stage >= 0)
    return jaw, stage, rows


def quota(epoch):
    # Largest remainders, apportioned cumulatively to keep the budget exact.
    def cumulative(k):
        scaled = 10243 * k * SHARES
        count = scaled // 100
        extra = int(10243 * k - count.sum())
        count[np.argsort(-(scaled % 100), kind="stable")[:extra]] += 1
        return count

    return cumulative(epoch) - cumulative(epoch - 1)


def balanced_plans(ds, epoch):
    rng = np.random.default_rng(13000 + 42 + epoch)
    # Retain two real prefix anchors in each full optimizer batch.
    starts = np.concatenate([rng.permutation(list(ds.first)) for _ in range(640 // len(ds.first) + 1)])[
        :640
    ]
    remaining = quota(epoch) - np.bincount(ds.stage[starts], minlength=5)
    assert min(remaining) > 0
    groups = []
    for pool, count in zip(ds.stage_pools, remaining):
        # Shuffle four nearby windows as a unit to reuse images in a microbatch.
        passes = []
        for _ in range((int(count) - 1) // len(pool) + 1):
            shift = int(rng.integers(0, 4))
            ordered = np.roll(pool, shift)
            passes.append(
                np.concatenate(
                    [ordered[4 * i : 4 * i + 4] for i in rng.permutation((len(pool) + 3) // 4)]
                )
            )
        ids = np.concatenate(passes)[:count]
        groups.extend(ids[i : i + 4] for i in range(0, len(ids), 4))
    ordinary = np.concatenate([groups[i] for i in rng.permutation(len(groups))])
    assert len(ordinary) == 9603
    for batch in range(320):
        values = np.r_[starts[2 * batch : 2 * batch + 2], ordinary[30 * batch : 30 * batch + 30]].reshape(
            4, 8
        )
        ordinary_mask = np.ones_like(values, dtype=bool)
        ordinary_mask[0, :2] = False
        yield values, ordinary_mask, np.zeros(4, bool)
    yield ordinary[-3:].reshape(1, 3), np.ones((1, 3), bool), np.zeros(4, bool)
