"""Check fresh Pika intent and compare six-axis targets on the same archived run."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def unit_cases(module):
    def closed_jaw():
        jaw = module.Binary17()
        jaw.confirm_open_start(66.)
        for i in range(3):
            assert jaw.next_target(44., 30_000_000 * i, trusted=True) == (41. if i == 2 else None)
        jaw.written(41., 60_000_000)
        return jaw

    for unwanted, trusted in [(52., True), (44., True), (60., False)]:
        jaw = closed_jaw()
        for i in range(3, 6):
            assert jaw.next_target(60., 30_000_000 * i, trusted=True) is None
        for i in range(6, 70):
            assert jaw.next_target(unwanted, 30_000_000 * i, trusted=trusted) is None
        for i in range(70, 73):
            assert jaw.next_target(60., 30_000_000 * i, trusted=True) == (66. if i == 72 else None)

    jaw = closed_jaw()
    for i in range(3, 70):
        goal = jaw.next_target(60., 30_000_000 * i, trusted=True)
        assert goal == (66. if i == 69 else None)
    jaw.written(66., 69 * 30_000_000)
    for i in range(160, 270):
        assert jaw.next_target(44. if i % 7 < 3 else 60., 30_000_000 * i, trusted=True) is None
    jaw.confirm_open_start(66.)
    for i in range(3):
        assert jaw.next_target(44., 30_000_000 * i, trusted=True) == (41. if i == 2 else None)

    jaw = closed_jaw()
    for i in range(3, 69):
        assert jaw.next_target(60., 30_000_000 * i, trusted=True) is None
    for i in range(74, 77):
        assert jaw.next_target(60., 30_000_000 * i, trusted=True) == (66. if i == 76 else None)

    preview = module.Binary17Preview()
    def virtual(stamp, width, session=1):
        return preview.observe(session, 30_000_000 * stamp, width, 66.)["virtual_goal_mm"]

    intents = [(i, virtual(i, 44. if i < 3 else 60.)) for i in range(70)]
    assert [(i, width) for i, width in intents if width is not None] == [(2, 41.), (69, 66.)]
    assert all(virtual(i, 44.) is None for i in range(100, 106))
    assert [virtual(i, 44., session=2) for i in range(110, 113)] == [None, None, 41.]
    return dict(no_stale_neutral_or_opposite_or_untrusted=True, fresh_three_frame_confirmation=True,
                spacing_guard_s=2, gap_resets_votes=True, one_cycle_per_run=True,
                preview_preserves_release_across_frame_gaps=True, next_session_rearms=True)


def archive_replay(runner, module, rows, initial_ns):
    profile = runner.PROFILES[runner.NATIVE_SIX]
    clock = [initial_ns]
    arm_targets, jaw_targets = [], []
    state = SimpleNamespace(active=True)
    state.ready = lambda now: None
    state.observation_sample = lambda now: (state.measured, {})
    arm = SimpleNamespace(command=lambda target, receipt: arm_targets.append(target[:6]))
    def write(width, *, deadline_ns):
        assert clock[0] < deadline_ns
        jaw_targets.append([width, (clock[0] - initial_ns) / 1e9])
        return clock[0]
    prior = sys.modules.get("binary17")
    sys.modules["binary17"] = module
    try:
        session = runner.Session(state, arm, lambda row: None, initial_ns, b3_tracking=True, profile=profile)
    finally:
        if prior is None:
            sys.modules.pop("binary17", None)
        else:
            sys.modules["binary17"] = prior
    session.gripper = SimpleNamespace(verify_feedback=lambda *a, **kw: None, command_once=write)
    session.started = session.last_sent = initial_ns
    session.previous = rows[0]["measured_at_send"]
    session.jaw_control.confirm_open_start(session.previous[6])
    with patch.object(runner.time, "monotonic_ns", lambda: clock[0]):
        for row in rows:
            clock[0] = session.beat = row["mono_ns"]
            session.requested = row["stamp"]
            state.measured = row["measured_at_send"]
            message = {key: row[key] for key in ("stamp", "p", "q", "full", "images")}
            session.prediction(message, clock[0])
    return arm_targets, jaw_targets


if __name__ == "__main__":
    console, baseline, candidate, archive, out = (Path(arg).resolve() for arg in sys.argv[1:])
    sys.path.insert(0, str(console))
    import runner
    old = load_module(baseline, "binary17_old")
    new = load_module(candidate, "binary17_new")
    entries = [json.loads(line) for line in archive.read_text(encoding="utf-8").splitlines()]
    reference = next(row["mono_ns"] for row in entries if row["event"] == "start")
    rows = [row for row in entries if row.get("mode") == "execute" and row["event"] == "prediction"]
    assert entries[0]["policy"]["sha256"] == runner.PROFILES[runner.NATIVE_SIX]["sha256"]
    checks = unit_cases(new)
    before_arm, before_jaw = archive_replay(runner, old, rows, reference)
    after_arm, after_jaw = archive_replay(runner, new, rows, reference)
    assert before_arm == after_arm and len(after_arm) == 417
    assert [x[0] for x in before_jaw] == [41., 66., 41., 66.]
    assert [x[0] for x in after_jaw] == [41., 66.], after_jaw
    results = dict(checks=checks, session=archive.stem, arm_targets_equal=len(after_arm),
                   binary_targets_before=before_jaw, binary_targets_after=after_jaw, physical_commands=0)
    out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results))
