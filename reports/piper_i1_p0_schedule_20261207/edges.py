"""Offline boundary checks for I1 pairing and action indexing, no SDK."""

import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(sys.argv[1]).resolve())]
from i1_schedule import latest_window, seq_of, stamp_of
from i1_policy import I1Predictor, PIXELS


def groups(n, shift=6):
    return [
        [
            dict(sequence=i + origin, host_monotonic_ns=(1000 + 33 * i + offset) * 1_000_000)
            for i in range(n)
        ]
        for origin, offset in [(1, 0), (105, shift)]
    ]


g = groups(60)
assert seq_of(latest_window(g, (1, 105))[-1]) == (60, 164)
assert not latest_window(g, (60, 164))
assert not latest_window([g[0], g[1][:-1]], (59, 163))
gap = groups(10)
del gap[0][6]
assert len(latest_window(gap, (6, 110))) == 3
broken = groups(14)
for view in broken:
    for x in view[8:]:
        x["host_monotonic_ns"] += 40_000_000
assert len(latest_window(broken, (8, 112))) == 6
assert len(latest_window(groups(8, 20), (0, 0))) == 8
assert len(latest_window(groups(8, 21), (0, 0))) < 8
phase = groups(29, 16)
last = (0, 0)
for t in (280, 365, 440, 517, 580, 648, 720, 798):
    visible = [[x for x in view if x["host_monotonic_ns"] <= (1000 + t) * 1_000_000] for view in phase]
    w = latest_window(visible, last)
    assert len(w) == 8
    assert stamp_of(w[-1]) == max(x[-1]["host_monotonic_ns"] for x in visible)
    last = seq_of(w[-1])

model = I1Predictor.__new__(I1Predictor)
model.history = deque(maxlen=8)
model.execution = 0
model.reset_history()
anchors = []


def solve(frames, feedback, anchor):
    anchors.append(anchor.tolist())
    return np.repeat(np.arange(8, dtype=np.float32)[:, None], 7, axis=1)


model._rollout = solve


def call(n, execution, ack=None):
    w = latest_window(groups(n), (0, 0))
    data = np.zeros((len(w), *PIXELS), np.uint8)
    q = dict(
        mode_at_query="execute" if execution else "preview",
        execution=execution,
        q=[0.1] * 7,
        previous_stamp=ack,
        previous_sent=[n / 100.0] * 7,
    )
    model.predict_window(data, q, [stamp_of(p) for p in w], [seq_of(p) for p in w])
    return model.trace.get("offset"), stamp_of(w[-1])


assert call(7, 0)[0] is None
assert call(8, 0)[0] == 0
offset, ack = call(9, 17)
assert offset == 0 and model.trace["solve_reason"] == "session_changed"
for n, expected in [(11, 2), (12, 3), (16, 7), (17, 0), (20, 3), (30, 0)]:
    offset, ack = call(n, 17, ack)
    assert offset == expected
    if not offset:
        assert abs(anchors[-1][0] - n / 100.0) < 1e-6
assert len(anchors) == 4
try:
    call(31, 17, ack - 1)
except ValueError as error:
    assert "确认" in str(error)
else:
    raise AssertionError("Missing previous dispatch ack")
assert not model.history
assert call(32, 0)[0] == 0
print(
    json.dumps(
        dict(
            phase_samples=8,
            gaps_and_skew=True,
            no_duplicate_end=True,
            preview_execution_reset=True,
            ack_check=True,
            skipped_indices=True,
            actual_anchor=True,
            no_clipping_restart=True,
        )
    )
)
