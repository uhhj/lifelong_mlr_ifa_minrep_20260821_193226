"""Exercise console feedback, rejected starts and recovery with simulated devices."""

import json
from pathlib import Path
import sys


def check(station, fixture, observations):
    sys.path.insert(0, str(station))
    source = fixture.read_text(encoding="utf8")
    edits = (
        ('def exercise(case, key=runner.B1_FIXED_GRIP):',
         'def exercise(case, feedback_deg, key=runner.B1_WRIST_GRIP):'),
        ("    if case == 'outside_pose':\n        angles[0] += math.radians(30)",
         '    valid = angles.copy()\n    angles[:] = map(math.radians, feedback_deg)'),
        ('    stop_requested = False', '    stop_requested = False\n    accepted_stamps = []\n    paused = 0'),
        ('        nonlocal step, stamp, attempts', '        nonlocal step, stamp, attempts, paused'),
        ("        if step > 580: raise AssertionError('virtual session exceeded its time budget')",
         '''        if step <= 16:
            if step == 16:
                assert not inference.outgoing
                assert any(msg.get('q') and not msg['ready'] for msg in ui.outgoing)
            clock.now += 33_000_000
            ui.incoming = {'op': 'beat'}
            return [ui], [], []
        if case == 'recover' and step == 101:
            angles[:] = valid
        if step == 135:
            ui.incoming = {'op': 'close'}
            return [ui], [], []
        assert step < 136'''),
        ("        q = inference.outgoing[-1]\n        phase =",
         '''        q = inference.outgoing[-1]
        if q['q'] is None:
            assert q['feedback_ns'] is None and 'gripper_feedback' not in q
            assert q['mode_at_query'] == 'preview' and not q['execution']
            paused += 1
            accepted_stamps.clear()
            return [], [], []
        accepted_stamps.append(stamp)
        phase ='''),
        ("full=case!='stale_prediction' or not mode_started,",
         "full=len(accepted_stamps) >= 8,"),
    )
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError("Unexpected guard fixture baseline")
        source = source.replace(old, new)
    stop = source.index("    end=lines[-1]")
    source = source[:stop] + '''    measured = [msg for msg in ui.outgoing if msg.get('text', '').startswith('只读预览 · 起姿')]
    assert measured and all(not row['ready'] and 'pred' not in row for row in measured)
    assert [round(math.degrees(angle), 3) for angle in measured[0]['q'][:6]] == feedback_deg
    for axis in ('J2', 'J3', 'J5'):
        assert axis in measured[0]['text']
    assert paused and attempts == 0 and events == []
    assert any(row.get('event') == 'start_rejected' for row in lines)
    assert lines[-1]['outcome'] == 'preview' and lines[-1]['detail'] == '已结束只读预测'
    predictions = [msg for msg in ui.outgoing if msg.get('ready')]
    assert bool(predictions) == (case == 'recover')
    if predictions:
        first = predictions[0]
        assert first['q'][:6] == valid and len(accepted_stamps) >= 8
    return dict(case=case, first_angles_visible_without_cameras=True, out_of_range_queries=paused,
                execution_attempts=attempts, motor_calls=len(events), recovered=bool(predictions))
'''
    namespace = {"__name__": "offline_pose_readout_fixture"}
    exec(compile(source, str(fixture), "exec"), namespace)
    runs = observations["preview_runs"]
    singular = next(run["feedback_deg"] for run in runs if run["jacobian_rank"] == 5)
    limit = next(run["feedback_deg"] for run in runs if run.get("reproduced_axes"))
    exercise = namespace["exercise"]
    return [exercise("singular", singular), exercise("feedback_limit", limit), exercise("recover", singular)]


if __name__ == "__main__":
    station, fixture, evidence = map(Path, sys.argv[1:])
    print(json.dumps(check(station, fixture, json.loads(evidence.read_bytes())), indent=2))
