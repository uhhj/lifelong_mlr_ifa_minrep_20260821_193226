"""Exercise the real console guard with the prior virtual motor/feedback fixture."""

import json
from pathlib import Path
import sys


def check(station, fixture):
    sys.path.insert(0, str(station))
    source = fixture.read_text(encoding="utf8")
    edits = [
        ("def exercise(case, key=runner.B1_FIXED_GRIP):", "def exercise(case, key=runner.B1_FIXED_GRIP):\n    height_only = case == 'height_preview'\n    if height_only: key = runner.B1_WRIST_GRIP"),
        ("if step == 85: op = 'confirm'", "if step == 85: op = 'confirm'\n            if height_only and step==87: op='start'\n            if height_only and step==105: op='close'"),
        ("clock.now += 1_000_000\n        q =", "clock.now += 111_356_000 if case=='archive_stale' and mode_started else 1_000_000\n        q ="),
        ("        if not q['q']:", """        if height_only:
            aligned = step >= 96
            inference.incoming.update(close_intent=True, height_observation=dict(
                stamp=stamp, aligned=aligned, height_source='primary' if aligned else None,
                relative_height_mm=1.0 if aligned else 16.1, wrist_source='direct',
                reason='eligible' if aligned else 'height'))
        if not q['q']:"""),
        ("            runner.guard(ui,key,None)", "            runner.guard(ui,key,None,height_only=height_only)"),
        ("    assert ready or gate_locked", """    if height_only:
        records = [r for r in lines if r['event'] == 'b1_height_preview']
        release = [r for r in records if r['virtual_close_mm'] is not None]
        assert len(refusals)==3 and lines[0]['b1_relative_height_preview_only']
        assert events==[] and attempts==0 and not ready and end['outcome']=='preview'
        assert any(r['observations']['relative_height_mm']==16.1 and not r['sample_eligible'] for r in records)
        assert len(release)==1 and release[0]['aligned_ticks']==3
        return dict(case=case, refused_start_commands=len(refusals), motor_calls=len(events),
                    physical_execution_ready=bool(ready), virtual_goals=len(release))
    assert ready or gate_locked"""),
        ("'stale_prediction':'八帧历史中断'", "'stale_prediction':'八帧历史中断','archive_stale':'实时预测过期'"),
    ]
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError(f"Could not identify prior fixture line: {old}")
        source = source.replace(old, new)
    env = {"__name__": "offline_console_fixture", "__file__": str(fixture)}
    exec(compile(source, str(fixture), "exec"), env)
    cases = ("preview_only", "return_pending", "unknown_mode", "confirm_only", "outside_pose", "usb_unready",
             "success", "failed", "stop", "close", "deadline", "release", "heartbeat", "stale_prediction",
             "no_stop_ack", "archive_stale", "height_preview")
    return [env["exercise"](case) for case in cases]


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
